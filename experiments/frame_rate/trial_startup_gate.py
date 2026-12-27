"""Recheck the 5 Hz and 10 Hz runs unlocked by the joint startup matcher."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from evaluate import _attach_association_caches, _evaluate_case, _image_key, _memoize, _new_policy, _save_progress
from goal_second_view import match_with_second_view
from startup_rgbd_v2 import StartupRGBDRefined
from trial_arrival import POLICY_ARMS, TRAINING_SEED
from trial_guard_recovery import REPLICATION_SEED, relock_with_guard
from trial_localization import verified_associations
from trial_rgbd_tracking import load_policy_configs, load_study_context
from trial_second_goal_view import YAW_OFFSET_RAD, second_image
from trial_spawn_clearance import SpawnSession, read_rows, result_key
from trial_startup_rgbd import frame_key


DEPTH_ERROR_LIMIT = 0.065
PHOTO_ERROR_LIMIT = 0.060


def run(study, depth_index, output):
    previous = output / 'navigation-trials.jsonl'
    probes = json.loads((output / 'startup-probes.json').read_text(encoding='utf-8'))
    refined = {(r['task']['id'], r['policy_arm']): r for r in probes if 'error_m' in (r.get('fallback') or {})}
    controls = [r for r in read_rows(previous) if r['variant'] == 'joint_retrieval_refinement'
                and (r['task_id'], r['policy_arm']) in refined and r['initial_localization_error_m'] is not None]
    if not controls:
        raise ValueError('No newly localized startup cases to recheck')

    protocol, first, hashes, session, models = load_study_context(study, SpawnSession, controls[0]['test_seed'])
    second, second_hashes = load_policy_configs(study, protocol, REPLICATION_SEED)
    configs = {TRAINING_SEED: first, REPLICATION_SEED: second}
    checkpoints = {TRAINING_SEED: hashes, REPLICATION_SEED: second_hashes}
    models_by_seed = {TRAINING_SEED: models, REPLICATION_SEED: {
        arm: _new_policy(config, config['local_policy']['checkpoint']) for arm, config in second.items()
    }}
    digest = sha256(json.dumps(dict(prior=sha256(previous.read_bytes()).hexdigest(), checkpoints=checkpoints,
                                   depth_limit=DEPTH_ERROR_LIMIT, photo_limit=PHOTO_ERROR_LIMIT),
                               sort_keys=True).encode()).hexdigest()
    destination = output / 'stricter-gate-trials.jsonl'
    rows = read_rows(destination) if destination.exists() else []
    results = {result_key(r): r for r in rows}
    expected = {(r['task_id'], r['training_seed'], r['policy_arm'], name)
                for r in controls for name in ('joint_retrieval_refinement', 'strong_image_gate')}
    if (len(results) != len(rows) or not set(results) <= expected
            or any(r['protocol_sha256'] != digest for r in rows)):
        raise ValueError('Existing gate trials differ from the paired study')

    database = session.navigator.database
    _attach_association_caches(database)
    weight = first[POLICY_ARMS[0]]['gsnav']['localization']['depth_alignment_weight']
    original_goal, live_frame = verified_associations(database, weight)
    refined_pose = _memoize(StartupRGBDRefined(database.atlas, depth_index).localize, frame_key)

    for control in controls:
        task_id, seed, arm, _ = result_key(control)
        key = task_id, seed, arm, 'strong_image_gate'
        if key in results:
            continue
        probe = refined[task_id, arm]
        task = dict(probe['task'], start=control['start'])
        if control['checkpoint_sha256'] != checkpoints[seed][arm] or task['goal'] != control['goal']:
            raise ValueError('Gate comparison must use the same route and checkpoint')
        evidence = []

        def initial(frame, *, prior=None):
            if prior is not None:
                return live_frame(frame, prior=prior)
            if sha256(repr(frame_key(frame)).encode()).hexdigest() != probe['frame_sha256']:
                raise ValueError('Startup frame differs from the paired trial')
            estimate = refined_pose(frame)
            depth_error, photo_error = estimate.depth_relative_mae, estimate.photometric_mae
            accepted = depth_error <= DEPTH_ERROR_LIMIT and photo_error <= PHOTO_ERROR_LIMIT
            evidence.append(dict(depth_error=depth_error, photo_error=photo_error, accepted=accepted))
            if not accepted:
                raise ValueError('startup image evidence rejected by the stricter RGB-D gate')
            return estimate

        goal = original_goal
        if control['goal_input'] == 'two_views':
            extra = second_image(session, task)

            def goal(rgb, intrinsics):
                return match_with_second_view(rgb, extra, intrinsics, original_goal, database.atlas,
                                              yaw_offset_rad=YAW_OFFSET_RAD)

            goal = _memoize(goal, _image_key)
        events = []

        def record(event):
            events.append(dict(event, sim_time_s=session.step_index * session.control_period))

        config = configs[seed][arm]
        with (
            patch.object(database, 'localize_goal', goal),
            patch.object(database, 'localize_frame', initial),
            relock_with_guard(session, config, record),
        ):
            trial = _evaluate_case(session, config, models_by_seed[seed][arm], control['test_seed'], control['case'],
                                   task, protocol['max_sim_seconds'])
        if session.placement_contact or session.placement_fallen or len(evidence) != 1:
            raise ValueError('The trial did not reach the expected clear-placement gate')
        trial.update(task_id=task_id, test_seed=control['test_seed'], case=control['case'], split=control['split'],
                     training_seed=seed, policy_arm=arm, variant=key[-1], start=task['start'], goal=task['goal'],
                     entrance_gate=evidence[0], intervention_events=events, arrival_events=session.arrival_events,
                     checkpoint_sha256=checkpoints[seed][arm], protocol_sha256=digest,
                     reused=False, **protocol['arms'][arm])
        results[result_key(control)] = dict(control, reused=True, previous_protocol_sha256=control['protocol_sha256'],
                                            protocol_sha256=digest)
        results[key] = trial
        _save_progress(destination, results)
        brief = {k: v for k, v in trial.items() if k not in ('intervention_events', 'arrival_events')}
        print(json.dumps(dict(brief, stage='gate_navigation'), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--depth-index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.study, args.depth_index, args.output)


if __name__ == '__main__':
    main()
