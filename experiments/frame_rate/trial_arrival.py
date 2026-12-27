"""Compare Go2 stopping rules with a fixed, simulator-measured arrival radius."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from evaluate import _attach_association_caches, _evaluate_case, _held_out_cases, _save_progress
from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.live_sim import Session
from probe_localization import EXCLUDED_SEEDS, FRESH_CASES, FRESH_SEEDS
from trial_localization import verified_associations


ARMS = ('baseline', 'tight_stop', 'visual_confirmation')
POLICY_ARMS = ('5hz-4frames', '10hz-7frames')
TRAINING_SEED = 71
DIAGNOSTIC = ((55101, 1), (55101, 2), (25101, 1), (35101, 2), (55101, 0), (55101, 3))
TEST_SEEDS = (65101, 75101)
TEST_CASES = 3
APPROACH_RADIUS_M = 0.14
MAX_CORRECTION_DISTANCE_M = 0.45
MAX_CORRECTION_SECONDS = 6.0
NEAR_GOAL_TRACKING_M = 0.60


class ArrivalSession(Session):
    def reset(self):
        self.arrival_events = []
        self.correction_step = None
        super().reset()

    def capture(self):
        super().capture()
        self.last_capture_step = self.step_index

    def snapshot(self, event):
        row = dict(event=event, sim_s=self.step_index * self.control_period,
                   ground_truth_xy=self.plant.xyyaw[:2].tolist(),
                   estimate_xy=self.navigator.tracker.x[:2].tolist(),
                   goal_image_xy=self.navigator.goal.image_position_xy.tolist(),
                   goal_projected_xy=self.navigator.goal.navigation_position_xy.tolist(),
                   ground_truth_goal_xy=self.goal_marker.tolist())
        self.arrival_events.append(row)
        return row

    def tick(self):
        if (self.status == 'running' and self.correction_step is not None
                and (self.step_index - self.correction_step) * self.control_period >= MAX_CORRECTION_SECONDS):
            self.finish('failed', 'arrival_correction_time_limit')
            return

        previous_status = self.status
        radius = self.navigator.stopping_radius
        visual_interval = self.visual_interval
        if self.stop_rule == 'near_goal_tracking' and self.status == 'running':
            position = self.navigator.tracker.x[:2]
            goal = self.navigator.goal.navigation_position_xy
            if np.linalg.norm(position - goal) <= NEAR_GOAL_TRACKING_M:
                # Let the delayed estimate reach the tracker before requesting another image match.
                self.visual_interval = self.sensor_interval if self.pending is None else self.step_index + 1
        if self.stop_rule == 'tight_stop' or self.correction_step is not None:
            self.navigator.stopping_radius = APPROACH_RADIUS_M
        try:
            super().tick()
        finally:
            self.navigator.stopping_radius = radius
            self.visual_interval = visual_interval
        if previous_status == 'running' and self.status == 'braking':
            self.snapshot('brake_entry')
        elif previous_status == 'braking' and self.status == 'reached':
            self.snapshot('brake_exit')
            if self.stop_rule == 'visual_confirmation':
                self.confirm_arrival(radius)

    def confirm_arrival(self, radius):
        interval = (self.step_index - self.last_capture_step) * self.control_period
        observe = self.sensors.observe

        def observe_stop(view, base, xyyaw, _interval):
            return observe(view, base, xyyaw, interval)

        self.pending = None
        with patch.object(self.sensors, 'observe', observe_stop):
            self.capture()
        navigator = self.navigator
        tracker = navigator.tracker
        prior = tracker.matrix() @ self.scene.mount
        try:
            try:
                estimate = navigator.database.localize_frame(self.frame, prior=prior)
            except ValueError:
                estimate = navigator.database.atlas.localize(
                    self.frame.rgb, self.frame.K, prior=prior, depth_m=self.frame.depth_m, valid=self.frame.valid,
                )
        except ValueError as error:
            self.snapshot('confirmation_unavailable')['detail'] = str(error)
            self.finish('failed', 'arrival_pose_unconfirmed')
            return

        observed = tracker.measurement(estimate, self.frame.T_odometry_base)
        accepted = self.apply_visual(self.frame, estimate)
        row = self.snapshot('confirmation')
        row.update(measured_xy=observed[:2].tolist(), accepted=accepted,
                   match_method=getattr(estimate, 'method', 'sparse_pnp'))
        distance = np.linalg.norm(observed[:2] - navigator.goal.navigation_position_xy)
        if not accepted:
            self.finish('failed', 'arrival_pose_unconfirmed')
        elif distance <= radius:
            self.finish('reached')
        elif self.correction_step is None and distance <= MAX_CORRECTION_DISTANCE_M:
            goal = navigator.goal
            navigator.plan()
            if np.array_equal(goal.navigation_position_xy, navigator.goal.navigation_position_xy):
                self.correction_step = self.step_index
                self.status, self.reason = 'running', None
            else:
                navigator.goal = goal
                self.finish('failed', 'arrival_correction_target_changed')
        else:
            self.finish('failed', 'arrival_outside_confirmed_radius')


def routes(study, session, split, policy_arm):
    scene = session.scene
    if split == 'diagnostic':
        return [(seed, case, scene.tasks(seed, case + 1)[case]) for seed, case in DIAGNOSTIC]
    excluded = [task for seed in (*EXCLUDED_SEEDS, *FRESH_SEEDS) for task in scene.tasks(seed, FRESH_CASES)]
    for name in ('train', 'validation'):
        path = study / 'data' / policy_arm / name / 'manifest.json'
        excluded.extend(entry['task'] for entry in json.loads(path.read_text())['episodes'])
    return _held_out_cases(scene, TEST_SEEDS, TEST_CASES, {task['id'] for task in excluded}, excluded)


def run(study, output, split, policy_arm, arms):
    protocol = json.loads((study / 'protocol.json').read_text())
    models = json.loads((study / 'models_summary.json').read_text())
    arm_config = protocol['arms'][policy_arm]
    config = load_config(study / f'{policy_arm}.json')
    checkpoint = study / 'models' / policy_arm / str(TRAINING_SEED) / 'policy.pt'
    checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != models[policy_arm][str(TRAINING_SEED)]['sha256']:
        raise ValueError('Checkpoint differs from the frame-rate benchmark')
    config['local_policy']['checkpoint'] = str(checkpoint.resolve())
    cv2.setNumThreads(1)
    session = ArrivalSession(config, 0, seed=55101)
    if (session.navigator.stopping_radius != protocol['success_radius_m']
            or session.scene.manifest['source_sha256'] != protocol['map_sha256']
            or config['rates']['sensor_hz'] != arm_config['sensor_hz']
            or session.navigator.policy.history.maxlen != arm_config['context_frames']):
        raise ValueError('Unexpected map, arrival radius, sensor rate, or policy context')
    cases = routes(study, session, split, policy_arm)
    database = session.navigator.database
    _attach_association_caches(database)
    verify_goal, verify_live = verified_associations(database, config['gsnav']['localization']['depth_alignment_weight'])
    spec = dict(arms=arms, config=config, checkpoint_sha256=checkpoint_hash, cases=cases,
                evaluation_radius_m=protocol['success_radius_m'], simulation_limit_s=protocol['max_sim_seconds'],
                approach_radius_m=APPROACH_RADIUS_M, correction_distance_m=MAX_CORRECTION_DISTANCE_M,
                correction_seconds=MAX_CORRECTION_SECONDS)
    if 'near_goal_tracking' in arms:
        spec['near_goal_tracking_m'] = NEAR_GOAL_TRACKING_M
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    expected = {(seed, case, task['id'], arm) for seed, case, task in cases for arm in arms}
    results = {}
    if output.exists():
        for line in output.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = row['test_seed'], row['case'], row['task_id'], row['variant']
            if key not in expected or key in results or row['protocol_sha256'] != digest:
                raise ValueError(f'Unexpected existing trial {key}')
            results[key] = row

    output.parent.mkdir(parents=True, exist_ok=True)
    with patch.object(database, 'localize_goal', verify_goal), patch.object(database, 'localize_frame', verify_live):
        for index, (seed, case, task) in enumerate(cases):
            offset = index % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                key = seed, case, task['id'], arm
                if key in results:
                    continue
                session.stop_rule = arm
                row = _evaluate_case(session, config, session.navigator.policy, seed, case, task,
                                     protocol['max_sim_seconds'])
                row.update(test_seed=seed, case=case, task_id=task['id'], variant=arm, split=split,
                           start=task['start'], goal=task['goal'], arrival_events=session.arrival_events,
                           correction_attempted=session.correction_step is not None,
                           policy_arm=policy_arm, training_seed=TRAINING_SEED, **arm_config,
                           checkpoint_sha256=checkpoint_hash, protocol_sha256=digest)
                results[key] = row
                _save_progress(output, results)
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('diagnostic', 'fresh'), required=True)
    parser.add_argument('--policy-arm', choices=POLICY_ARMS, default=POLICY_ARMS[0])
    stopping = parser.add_mutually_exclusive_group()
    stopping.add_argument('--only-near-tracking', action='store_const', dest='arms', const=('near_goal_tracking',))
    stopping.add_argument('--all-stop-rules', action='store_const', dest='arms', const=(*ARMS, 'near_goal_tracking'))
    parser.set_defaults(arms=ARMS)
    args = parser.parse_args()
    run(args.study, args.output, args.split, args.policy_arm, args.arms)


if __name__ == '__main__':
    main()
