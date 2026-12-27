"""Audit single-photo goal recovery and compare navigation at 5 Hz and 10 Hz."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from evaluate import (_attach_association_caches, _evaluate_case, _held_out_cases, _image_key, _memoize,
                      _new_policy, _save_progress, _select_preset_goal)
from probe_localization import EXCLUDED_SEEDS, FRESH_CASES, FRESH_SEEDS
from trial_arrival import POLICY_ARMS, TEST_CASES, TEST_SEEDS, TRAINING_SEED
from trial_guard_recovery import CASES_PER_SEED, FRESH_TEST_SEEDS, REPLICATION_SEED, relock_with_guard
from trial_localization import verified_associations
from trial_navigation_variants import ROUTES_PER_SEED, TEST_ROUTE_SEEDS
from trial_rgbd_tracking import UNSEEN_CASES, UNSEEN_SEEDS, load_policy_configs, load_study_context
from trial_spawn_clearance import PROBE_CASES, PROBE_SEEDS, SpawnSession, read_rows, result_key

from goal_recovery import GoalRecovery
import goal_recovery
from spawn_clearance import SpawnClearance


DIAGNOSTIC = ((15101, 1), (35101, 0), (65101, 0), (105101, 0), (115101, 1), (145101, 1), (165101, 0))
DIAGNOSTIC_NAVIGATION = {(65101, 0), (105101, 0), (145101, 1)}
FRESH_GOAL_SEEDS = (185101, 195101)
GOALS_PER_SEED = 4
VARIANTS = ('original_goal_match', 'goal_recovery')


def route_cohort(study, scene):
    exclusions = (((*EXCLUDED_SEEDS, *FRESH_SEEDS), FRESH_CASES), (TEST_SEEDS, TEST_CASES),
                  (UNSEEN_SEEDS, UNSEEN_CASES), (TEST_ROUTE_SEEDS, ROUTES_PER_SEED),
                  (FRESH_TEST_SEEDS, CASES_PER_SEED + 1), (PROBE_SEEDS, PROBE_CASES))
    excluded = [task for seeds, count in exclusions for seed in seeds for task in scene.tasks(seed, count)]
    for arm in POLICY_ARMS:
        for purpose in ('train', 'validation'):
            path = study / 'data' / arm / purpose / 'manifest.json'
            excluded.extend(entry['task'] for entry in json.loads(path.read_text())['episodes'])
    fresh = _held_out_cases(scene, FRESH_GOAL_SEEDS, GOALS_PER_SEED, {task['id'] for task in excluded}, excluded)
    diagnostic = [(seed, case, scene.tasks(seed, case + 1)[case]) for seed, case in DIAGNOSTIC]
    return [('diagnostic', *case) for case in diagnostic] + [('fresh', *case) for case in fresh]


def measure(match, rgb, intrinsics, true_xy):
    started = perf_counter()
    try:
        estimate = match(rgb, intrinsics)
    except ValueError as error:
        return dict(accepted=False, reason=str(error), wall_s=perf_counter() - started)
    xy = estimate.T_navigation_camera[:2, 3]
    return dict(accepted=True, camera_xy=xy.tolist(), error_m=float(np.linalg.norm(xy - true_xy)),
                method=getattr(estimate, 'method', 'sparse_pnp'),
                photo_mae=getattr(estimate, 'photometric_mae', None), wall_s=perf_counter() - started)


def probe_goals(cohort, session, original, recover, output):
    probes = []
    for split, seed, case, task in cohort:
        _select_preset_goal(session, task)
        rgb, intrinsics, marker = session.goal_rgb, session.goal_K, session.goal_marker
        baseline = measure(original, rgb, intrinsics, marker)
        fallback = None if baseline['accepted'] else measure(recover, rgb, intrinsics, marker)
        row = dict(task=task, test_seed=seed, case=case, split=split, baseline=baseline, fallback=fallback,
                   goal_reference_xy=marker.tolist(), goal_rgb_sha256=sha256(rgb.tobytes()).hexdigest())
        probes.append(row)
        print(json.dumps(dict(row, stage='probe'), allow_nan=False), flush=True)
    output.write_text(json.dumps(probes, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return probes


def navigation_cases(probes, geometry):
    diagnostic = [row for row in probes if row['split'] == 'diagnostic'
                  and (row['test_seed'], row['case']) in DIAGNOSTIC_NAVIGATION]
    fresh = [row for row in probes if row['split'] == 'fresh']
    rejected = [row for row in fresh if not row['baseline']['accepted']]
    accepted = [row for row in fresh if row['baseline']['accepted']]
    selected = diagnostic + rejected[:2] + accepted[:1]
    cases = []
    for row in selected:
        placement = geometry.repair(row['task']['start'])
        chosen = placement['selected']
        if chosen is None:
            print(json.dumps(dict(stage='unplaced', task_id=row['task']['id'])), flush=True)
            continue
        cases.append(dict(task=dict(row['task'], start=chosen['start']), split=row['split'],
                          test_seed=row['test_seed'], case=row['case'], probe_baseline_accepted=row['baseline']['accepted']))
    return cases


def run(study, output):
    protocol, first, hashes, session, models = load_study_context(study, SpawnSession, DIAGNOSTIC[0][0])
    second, second_hashes = load_policy_configs(study, protocol, REPLICATION_SEED)
    configs = {TRAINING_SEED: first, REPLICATION_SEED: second}
    checkpoints = {TRAINING_SEED: hashes, REPLICATION_SEED: second_hashes}
    policies = {TRAINING_SEED: models, REPLICATION_SEED: {
        arm: _new_policy(config, config['local_policy']['checkpoint']) for arm, config in second.items()
    }}
    conditions = tuple((seed, arm, variant) for seed in configs for arm in POLICY_ARMS for variant in VARIANTS)
    cohort = route_cohort(study, session.scene)
    output.mkdir(parents=True, exist_ok=True)

    database = session.navigator.database
    _attach_association_caches(database)
    arm_config = first[POLICY_ARMS[0]]
    depth_weight = arm_config['gsnav']['localization']['depth_alignment_weight']
    original_goal, verify_live = verified_associations(database, depth_weight)
    recovery = GoalRecovery(database.atlas)

    def projectable(match):
        def localize(rgb, intrinsics):
            estimate = match(rgb, intrinsics)
            session.navigator.map.nearest(estimate.T_navigation_camera[:2, 3], tolerance=.5)
            return estimate
        return _memoize(localize, _image_key)

    original_goal = projectable(original_goal)
    recovery_goal = projectable(recovery.localize)

    def goal_with_recovery(rgb, intrinsics):
        try:
            return original_goal(rgb, intrinsics)
        except ValueError:
            return recovery_goal(rgb, intrinsics)

    probes = probe_goals(cohort, session, original_goal, recovery_goal, output / 'goal-probes.json')
    cases = navigation_cases(probes, SpawnClearance(session.scene.map, arm_config))
    spec = dict(configs=configs, checkpoints=checkpoints, conditions=conditions, cases=cases,
                recovery_sha256=sha256(Path(goal_recovery.__file__).read_bytes()).hexdigest(),
                maximum_sim_seconds=protocol['max_sim_seconds'], goal_radius_m=protocol['success_radius_m'])
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    expected = {(case['task']['id'], *condition) for case in cases for condition in conditions}
    trials = output / 'navigation-trials.jsonl'
    stored = read_rows(trials) if trials.exists() else []
    results = {result_key(row): row for row in stored}
    if (len(results) != len(stored) or not set(results) <= expected
            or any(row['protocol_sha256'] != digest for row in stored)):
        raise ValueError('Unexpected existing goal navigation trial')

    with patch.object(database, 'localize_frame', verify_live):
        for index, case in enumerate(cases):
            task = case['task']
            offset = index % len(conditions)
            for seed, arm, variant in conditions[offset:] + conditions[:offset]:
                key = task['id'], seed, arm, variant
                if key in results:
                    continue
                events = []

                def record(event):
                    events.append(dict(event, sim_time_s=session.step_index * session.control_period))

                goal_match = original_goal if variant == 'original_goal_match' else goal_with_recovery
                config = configs[seed][arm]
                with patch.object(database, 'localize_goal', goal_match), relock_with_guard(session, config, record):
                    row = _evaluate_case(session, config, policies[seed][arm], case['test_seed'], case['case'], task,
                                         protocol['max_sim_seconds'])
                if session.placement_contact or session.placement_fallen:
                    raise ValueError('Unexpected contact or fall after a clear placement')
                row.update(task_id=task['id'], test_seed=case['test_seed'], case=case['case'], split=case['split'],
                           policy_arm=arm, training_seed=seed, variant=variant, start=task['start'], goal=task['goal'],
                           probe_baseline_accepted=case['probe_baseline_accepted'], intervention_events=events,
                           arrival_events=session.arrival_events, checkpoint_sha256=checkpoints[seed][arm],
                           protocol_sha256=digest, **protocol['arms'][arm])
                results[key] = row
                _save_progress(trials, results)
                brief = {name: value for name, value in row.items() if name not in ('intervention_events', 'arrival_events')}
                print(json.dumps(dict(brief, stage='navigation'), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.study, args.output)


if __name__ == '__main__':
    main()
