"""Trace the guard on the paired RGB-D startup case that stalls after localization."""

import argparse
from copy import copy
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import action_guard
from evaluate import _attach_association_caches, _evaluate_case, _image_key, _memoize
from goal_second_view import match_with_second_view
from startup_rgbd_v2 import StartupRGBDRefined
from trial_arrival import POLICY_ARMS, TRAINING_SEED
from trial_guard_recovery import relock_with_guard
from trial_localization import verified_associations
from trial_rgbd_tracking import load_study_context
from trial_second_goal_view import YAW_OFFSET_RAD, second_image
from trial_spawn_clearance import SpawnSession, read_rows, result_key
from trial_startup_gate import DEPTH_ERROR_LIMIT, PHOTO_ERROR_LIMIT
from trial_startup_rgbd import frame_key


DEBUG_CASE = (105101, 0)


def replay_controls(path):
    previous = [row for row in read_rows(path) if (row['test_seed'], row['case']) == DEBUG_CASE]
    joint = {result_key(row)[:3]: row for row in previous if row['variant'] == 'joint_retrieval_refinement'}
    controls = []
    for row in previous:
        if row['variant'] != 'strong_image_gate':
            continue
        source = joint[result_key(row)[:3]]
        for field in ('start', 'goal', 'checkpoint_sha256'):
            if row[field] != source[field]:
                raise ValueError(f'Startup gate changed {field}')
        controls.append(dict(row, goal_input=source['goal_input']))
    return controls


def paired_associations(session, control, probe, original_goal, live_frame, refined):
    task = dict(probe['task'], start=control['start'])
    if task['goal'] != control['goal'] or control['goal_input'] != 'two_views':
        raise ValueError('Expected the original route and paired goal images')
    database = session.navigator.database
    extra = second_image(session, task)

    def goal(rgb, intrinsics):
        return match_with_second_view(rgb, extra, intrinsics, original_goal, database.atlas,
                                      yaw_offset_rad=YAW_OFFSET_RAD)

    def initial(frame, *, prior=None):
        if prior is not None:
            return live_frame(frame, prior=prior)
        if sha256(repr(frame_key(frame)).encode()).hexdigest() != probe['frame_sha256']:
            raise ValueError('Startup frame changed')
        estimate = refined(frame)
        if estimate.depth_relative_mae > DEPTH_ERROR_LIMIT or estimate.photometric_mae > PHOTO_ERROR_LIMIT:
            raise ValueError('Startup confidence changed')
        return estimate

    return task, _memoize(goal, _image_key), initial


def occupancy(shield, pose, footprint):
    cells = np.unique(shield._cells(np.asarray(pose)[None], footprint)[0], axis=0)
    inside = ((cells >= 0) & (cells < shield.map.free.shape)).all(axis=1)
    ids = tuple(cells[inside].T)
    obstacles = shield.map.obstacles[ids]
    return dict(outside=int((~inside).sum()), obstacle=int(obstacles.sum()),
                unknown=int((~shield.map.floor[ids] & ~obstacles).sum()))


def tracing_shield(session, samples):
    base = action_guard.ActionShield

    class TracingShield(base):
        def __init__(self, navigation, robot, options):
            super().__init__(navigation, robot, options)
            solid = copy(navigation)
            solid.floor = np.ones_like(navigation.floor)
            support = copy(navigation)
            support.obstacles = np.zeros_like(navigation.obstacles)
            self.collision_only = base(solid, robot, options)
            self.support_only = base(support, robot, options)

        def select(self, pose, velocities, probabilities, measured_velocity=None, **options):
            command, info = super().select(pose, velocities, probabilities, measured_velocity, **options)
            time_s = session.step_index * session.control_period
            if info['selected_token'] is not None or (samples and time_s < samples[-1]['time_s'] + .9):
                return command, info
            truth = session.plant.xyyaw.copy()
            clearance = {}
            for name, footprint in (('expanded', self.footprint), ('body', self.body_footprint)):
                clearance[name] = dict(estimate=occupancy(self, pose, footprint), true_pose=occupancy(self, truth, footprint))
            variants = {
                name: shield.select(pose, velocities, probabilities, measured_velocity, **options)[1]['feasible_actions']
                for name, shield in (('obstacles_and_bounds', self.collision_only),
                                     ('support_and_bounds', self.support_only))
            }
            standstill = np.zeros_like(measured_velocity)
            options_at_rest = dict(options, applied_command=standstill)
            at_rest = super().select(pose, velocities, probabilities, standstill, **options_at_rest)[1]
            truth_info = super().select(truth, velocities, probabilities, measured_velocity, **options)[1]
            samples.append(dict(time_s=time_s, estimated_pose=pose.tolist(), true_pose=truth.tolist(),
                                command=np.asarray(measured_velocity).tolist(), clearance=clearance,
                                feasible_actions=info['feasible_actions'], estimated_at_rest=at_rest['feasible_actions'],
                                at_true_pose=truth_info['feasible_actions'], **variants))
            return command, info

    return TracingShield


def run(study, depth_index, previous, output):
    controls = [row for row in replay_controls(previous / 'stricter-gate-trials.jsonl')
                if row['training_seed'] == TRAINING_SEED]
    if len(controls) != len(POLICY_ARMS):
        raise ValueError('Expected one previous control per policy arm')
    probes = json.loads((previous / 'startup-probes.json').read_text(encoding='utf-8'))
    probes = {(r['task']['id'], r['policy_arm']): r for r in probes}
    _, configs, hashes, session, models = load_study_context(study, SpawnSession, controls[0]['test_seed'])
    session.stop_rule = 'baseline'
    database = session.navigator.database
    _attach_association_caches(database)
    weight = configs[POLICY_ARMS[0]]['gsnav']['localization']['depth_alignment_weight']
    original_goal, live_frame = verified_associations(database, weight)
    refined = _memoize(StartupRGBDRefined(database.atlas, depth_index).localize, frame_key)
    rows = []

    for control in controls:
        arm = control['policy_arm']
        probe = probes[control['task_id'], arm]
        if control['checkpoint_sha256'] != hashes[arm]:
            raise ValueError('Checkpoint changed')
        task, goal, initial = paired_associations(session, control, probe, original_goal, live_frame, refined)

        samples, events = [], []
        config = configs[arm]
        with (
            patch.object(database, 'localize_goal', goal),
            patch.object(database, 'localize_frame', initial),
            patch.object(action_guard, 'ActionShield', tracing_shield(session, samples)),
            relock_with_guard(session, config, events.append),
        ):
            result = _evaluate_case(session, config, models[arm], control['test_seed'], control['case'], task, 12.)
        if session.placement_contact or session.placement_fallen or not samples:
            raise ValueError('Expected a clear starting pose with subsequent guard stops')
        row = dict(result, task_id=control['task_id'], policy_arm=arm, training_seed=TRAINING_SEED,
                   checkpoint_sha256=hashes[arm], samples=samples, guard=next(e for e in events if e['event'] == 'action_guard'))
        rows.append(row)
        output.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps(dict(row, samples=samples[:2]), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'depth-index', 'previous', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    run(args.study, args.depth_index, args.previous, args.output)


if __name__ == '__main__':
    main()
