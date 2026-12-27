"""Compare the action guard, visual relock, and checked short holds at both sensor rates."""

import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from evaluate import _attach_association_caches, _evaluate_case, _held_out_cases, _new_policy, _save_progress, _shared_config
from probe_localization import EXCLUDED_SEEDS, FRESH_CASES, FRESH_SEEDS
from trial_arrival import ArrivalSession, POLICY_ARMS, TEST_CASES, TEST_SEEDS, TRAINING_SEED
from trial_localization import verified_associations
from trial_navigation_variants import ROUTES_PER_SEED, TEST_ROUTE_SEEDS
from trial_rgbd_tracking import UNSEEN_CASES, UNSEEN_SEEDS, load_policy_configs, load_study_context

import action_guard
import visual_relock


DIAGNOSTIC = ((105101, 2), (115101, 1), (115101, 2))
FRESH_TEST_SEEDS = (125101, 135101)
CASES_PER_SEED = 2
REPLICATION_SEED = 72


@contextmanager
def relock_with_guard(session, config, record, *, short_hold=False):
    with visual_relock.visual_relock(session, config, record), action_guard.action_guard(
        session, config, record, short_hold=short_hold,
    ):
        yield


VARIANTS = {
    'baseline': lambda _session, _config, _record: nullcontext(),
    'action_guard': action_guard.action_guard,
    'guard_relock': relock_with_guard,
    'short_hold_relock': partial(relock_with_guard, short_hold=True),
}


def choose_routes(study, scene, split):
    if split == 'diagnostic':
        return [(seed, case, scene.tasks(seed, case + 1)[case]) for seed, case in DIAGNOSTIC]
    exclusions = (((*EXCLUDED_SEEDS, *FRESH_SEEDS), FRESH_CASES), (TEST_SEEDS, TEST_CASES),
                  (UNSEEN_SEEDS, UNSEEN_CASES), (TEST_ROUTE_SEEDS, ROUTES_PER_SEED))
    excluded = [task for seeds, count in exclusions for seed in seeds for task in scene.tasks(seed, count)]
    for arm in POLICY_ARMS:
        for purpose in ('train', 'validation'):
            path = study / 'data' / arm / purpose / 'manifest.json'
            excluded.extend(entry['task'] for entry in json.loads(path.read_text())['episodes'])
    if split == 'supplemental':
        routes = _held_out_cases(scene, FRESH_TEST_SEEDS, CASES_PER_SEED + 1,
                                 {task['id'] for task in excluded}, excluded)
        return [route for route in routes if route[1] == CASES_PER_SEED]
    return _held_out_cases(scene, FRESH_TEST_SEEDS, CASES_PER_SEED, {task['id'] for task in excluded}, excluded)


def result_key(row):
    return (row['test_seed'], row['case'], row['task_id'], row['training_seed'], row['policy_arm'], row['variant'])


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def reuse_diagnostic(replay, routes, protocol, hashes, digest):
    by_route = {(seed, case): task for seed, case, task in routes}
    result = {}
    for row in read_rows(replay):
        task = by_route.get((row['test_seed'], row['case']))
        if task is None or row['variant'] not in ('baseline', 'action_guard'):
            continue
        arm = row['policy_arm']
        if (row['training_seed'] != TRAINING_SEED or row['checkpoint_sha256'] != hashes[arm]
                or (row['task_id'], row['start'], row['goal']) != (task['id'], task['start'], task['goal'])
                or row['goal_radius_m'] != protocol['success_radius_m']
                or row['elapsed_s'] > protocol['max_sim_seconds']):
            raise ValueError('Diagnostic control differs from the previous study')
        key = result_key(row)
        if key in result:
            raise ValueError(f'Duplicate diagnostic control {key}')
        result[key] = dict(row, split='diagnostic', reused=True,
                           previous_protocol_sha256=row['protocol_sha256'], protocol_sha256=digest)
    if len(result) != len(routes) * len(POLICY_ARMS) * 2:
        raise ValueError('Missing diagnostic controls from the previous study')
    return result


def run(study, output, split, replay):
    protocol, primary, primary_hashes, session, primary_policies = load_study_context(study, ArrivalSession, DIAGNOSTIC[0][0])
    seeds = (TRAINING_SEED,) if split == 'diagnostic' else (TRAINING_SEED, REPLICATION_SEED)
    configs = {TRAINING_SEED: primary}
    hashes = {TRAINING_SEED: primary_hashes}
    policies = {TRAINING_SEED: primary_policies}
    if split != 'diagnostic':
        configs[REPLICATION_SEED], hashes[REPLICATION_SEED] = load_policy_configs(study, protocol, REPLICATION_SEED)
        policies[REPLICATION_SEED] = {}
        for arm, config in configs[REPLICATION_SEED].items():
            if _shared_config(config) != _shared_config(primary[arm]):
                raise ValueError('Expected the same evaluation settings for the replication model')
            policies[REPLICATION_SEED][arm] = _new_policy(config, config['local_policy']['checkpoint'])
    routes = choose_routes(study, session.scene, split)
    conditions = tuple((model_seed, arm, variant) for model_seed in seeds for arm in POLICY_ARMS for variant in VARIANTS)
    sources = {module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
               for module in (action_guard, visual_relock)}
    spec = dict(configs=configs, checkpoints=hashes, cases=routes, conditions=conditions, sources=sources,
                map_sha256=protocol['map_sha256'], true_goal_radius_m=protocol['success_radius_m'],
                maximum_sim_seconds=protocol['max_sim_seconds'],
                control_rows_source_sha256=sha256(replay.read_bytes()).hexdigest() if replay else None)
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    expected = {(seed, case, task['id'], *condition) for seed, case, task in routes for condition in conditions}
    results = reuse_diagnostic(replay, routes, protocol, primary_hashes, digest) if replay else {}
    if output.exists():
        persisted = set()
        for row in read_rows(output):
            key = result_key(row)
            if key not in expected or key in persisted or row['protocol_sha256'] != digest:
                raise ValueError(f'Unexpected existing result {key}')
            persisted.add(key)
            results[key] = row

    output.parent.mkdir(parents=True, exist_ok=True)
    database = session.navigator.database
    _attach_association_caches(database)
    depth_weight = primary[POLICY_ARMS[0]]['gsnav']['localization']['depth_alignment_weight']
    verify_goal, verify_frame = verified_associations(database, depth_weight)
    with patch.object(database, 'localize_goal', verify_goal), patch.object(database, 'localize_frame', verify_frame):
        for index, (seed, case, task) in enumerate(routes):
            offset = index % len(conditions)
            for model_seed, arm, variant in conditions[offset:] + conditions[:offset]:
                key = seed, case, task['id'], model_seed, arm, variant
                if key in results:
                    continue
                events = []

                def record(event):
                    events.append(dict(event, sim_time_s=session.step_index * session.control_period))

                config = configs[model_seed][arm]
                with VARIANTS[variant](session, config, record):
                    row = _evaluate_case(session, config, policies[model_seed][arm], seed, case, task,
                                         protocol['max_sim_seconds'])
                row.update(test_seed=seed, case=case, task_id=task['id'], start=task['start'], goal=task['goal'],
                           split=split, policy_arm=arm, variant=variant, training_seed=model_seed,
                           intervention_events=events, arrival_events=session.arrival_events, reused=False,
                           checkpoint_sha256=hashes[model_seed][arm], protocol_sha256=digest,
                           intervention_sources=sources, **protocol['arms'][arm])
                results[key] = row
                _save_progress(output, results)
                report = {k: v for k, v in row.items() if k not in ('arrival_events', 'intervention_events')}
                print(json.dumps(dict(report, event_count=len(events)), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('diagnostic', 'fresh', 'supplemental'), required=True)
    parser.add_argument('--replay-diagnostic-controls', type=Path)
    args = parser.parse_args()
    if args.replay_diagnostic_controls and args.split != 'diagnostic':
        parser.error('diagnostic controls apply only to diagnostic routes')
    run(args.study, args.output, args.split, args.replay_diagnostic_controls)


if __name__ == '__main__':
    main()
