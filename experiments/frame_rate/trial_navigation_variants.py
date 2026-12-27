"""Evaluate three navigation improvements on matched 5 Hz and 10 Hz routes."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from evaluate import _attach_association_caches, _evaluate_case, _held_out_cases, _save_progress
from probe_localization import EXCLUDED_SEEDS, FRESH_CASES, FRESH_SEEDS
from trial_arrival import ArrivalSession, POLICY_ARMS, TEST_CASES, TEST_SEEDS, TRAINING_SEED
from trial_localization import verified_associations
from trial_rgbd_tracking import UNSEEN_CASES, UNSEEN_SEEDS, load_study_context

import action_guard
import short_lookahead
import visual_relock


DIAGNOSTIC_ROUTES = ((25101, 0), (95101, 0), (35101, 2), (55101, 1))
TEST_ROUTE_SEEDS = (105101, 115101)
ROUTES_PER_SEED = 3


def select_routes(study, scene, split):
    if split == 'diagnostic':
        return [(seed, case, scene.tasks(seed, case + 1)[case]) for seed, case in DIAGNOSTIC_ROUTES]
    excluded = [task for seed in (*EXCLUDED_SEEDS, *FRESH_SEEDS) for task in scene.tasks(seed, FRESH_CASES)]
    for seeds, count in ((TEST_SEEDS, TEST_CASES), (UNSEEN_SEEDS, UNSEEN_CASES)):
        excluded.extend(task for seed in seeds for task in scene.tasks(seed, count))
    for arm in POLICY_ARMS:
        for purpose in ('train', 'validation'):
            path = study / 'data' / arm / purpose / 'manifest.json'
            excluded.extend(entry['task'] for entry in json.loads(path.read_text())['episodes'])
    return _held_out_cases(scene, TEST_ROUTE_SEEDS, ROUTES_PER_SEED, {task['id'] for task in excluded}, excluded)


def run(study, output, split):
    protocol, configs, hashes, session, policies = load_study_context(study, ArrivalSession, DIAGNOSTIC_ROUTES[0][0])
    routes = select_routes(study, session.scene, split)
    interventions = {
        'baseline': lambda _session, _config, _record: nullcontext(),
        'action_guard': action_guard.action_guard,
        'visual_relock': visual_relock.visual_relock,
        'short_lookahead': short_lookahead.short_lookahead,
    }
    conditions = tuple((arm, name) for arm in POLICY_ARMS for name in interventions)
    sources = {
        module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
        for module in (action_guard, visual_relock, short_lookahead)
    }
    spec = dict(conditions=conditions, checkpoints=hashes, configs=configs, routes=routes, sources=sources,
                map_sha256=protocol['map_sha256'], simulation_limit_s=protocol['max_sim_seconds'],
                target_radius_m=protocol['success_radius_m'])
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    valid = {(seed, case, task['id'], arm, variant) for seed, case, task in routes for arm, variant in conditions}
    rows = {}
    if output.exists():
        for line in output.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = row['test_seed'], row['case'], row['task_id'], row['policy_arm'], row['variant']
            if key not in valid or key in rows or row['protocol_sha256'] != digest:
                raise ValueError(f'Unexpected existing trial {key}')
            rows[key] = row

    output.parent.mkdir(parents=True, exist_ok=True)
    database = session.navigator.database
    _attach_association_caches(database)
    depth_weight = configs[POLICY_ARMS[0]]['gsnav']['localization']['depth_alignment_weight']
    verify_goal, verify_live = verified_associations(database, depth_weight)
    with patch.object(database, 'localize_goal', verify_goal), patch.object(database, 'localize_frame', verify_live):
        for index, (seed, case, task) in enumerate(routes):
            offset = index % len(conditions)
            for arm, variant in conditions[offset:] + conditions[:offset]:
                key = seed, case, task['id'], arm, variant
                if key in rows:
                    continue
                events = []

                def record(event):
                    events.append(dict(event, sim_time_s=session.step_index * session.control_period))

                with interventions[variant](session, configs[arm], record):
                    row = _evaluate_case(session, configs[arm], policies[arm], seed, case, task,
                                         protocol['max_sim_seconds'])
                row.update(test_seed=seed, case=case, task_id=task['id'], start=task['start'], goal=task['goal'],
                           split=split, policy_arm=arm, variant=variant, training_seed=TRAINING_SEED,
                           intervention_events=events, arrival_events=session.arrival_events,
                           checkpoint_sha256=hashes[arm], protocol_sha256=digest, intervention_sources=sources,
                           **protocol['arms'][arm])
                rows[key] = row
                _save_progress(output, rows)
                report = {k: value for k, value in row.items() if k not in ('intervention_events', 'arrival_events')}
                print(json.dumps(dict(report, intervention_event_count=len(events)), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('diagnostic', 'fresh'), required=True)
    args = parser.parse_args()
    run(args.study, args.output, args.split)


if __name__ == '__main__':
    main()
