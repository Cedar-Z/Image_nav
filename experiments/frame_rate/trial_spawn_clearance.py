"""Audit and compare collision-checked simulation starts at both sensor rates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from evaluate import _attach_association_caches, _evaluate_case, _held_out_cases, _new_policy, _route_cells, _save_progress
from probe_localization import EXCLUDED_SEEDS, FRESH_CASES, FRESH_SEEDS
from trial_arrival import ArrivalSession, POLICY_ARMS, TEST_CASES, TEST_SEEDS, TRAINING_SEED
from trial_guard_recovery import CASES_PER_SEED, FRESH_TEST_SEEDS, REPLICATION_SEED, relock_with_guard
from trial_localization import verified_associations
from trial_navigation_variants import ROUTES_PER_SEED, TEST_ROUTE_SEEDS
from trial_rgbd_tracking import UNSEEN_CASES, UNSEEN_SEEDS, load_policy_configs, load_study_context

import spawn_clearance


KNOWN = ((125101, 1), (135101, 1))
PROBE_SEEDS = (145101, 155101, 165101, 175101)
PROBE_CASES = 4
MAX_FRESH_CORRECTIONS = 3
TRAINING_SEEDS = (TRAINING_SEED, REPLICATION_SEED)
VARIANTS = ('original_spawn', 'clear_spawn')


class SpawnSession(ArrivalSession):
    def reset(self):
        super().reset()
        self.placement_contact = bool(self.plant.contact)
        self.placement_fallen = bool(self.plant.fallen)


def route_cohort(study, scene):
    exclusions = (((*EXCLUDED_SEEDS, *FRESH_SEEDS), FRESH_CASES), (TEST_SEEDS, TEST_CASES),
                  (UNSEEN_SEEDS, UNSEEN_CASES), (TEST_ROUTE_SEEDS, ROUTES_PER_SEED),
                  (FRESH_TEST_SEEDS, CASES_PER_SEED + 1))
    excluded = [task for seeds, count in exclusions for seed in seeds for task in scene.tasks(seed, count)]
    for arm in POLICY_ARMS:
        for purpose in ('train', 'validation'):
            path = study / 'data' / arm / purpose / 'manifest.json'
            excluded.extend(entry['task'] for entry in json.loads(path.read_text())['episodes'])
    diagnostic = [(seed, case, scene.tasks(seed, case + 1)[case]) for seed, case in KNOWN]
    fresh = _held_out_cases(scene, PROBE_SEEDS, PROBE_CASES, {task['id'] for task in excluded}, excluded)
    return diagnostic, fresh, excluded


def placements(study, session, config, output):
    diagnostic, fresh, excluded = route_cohort(study, session.scene)
    original_pairs = {_route_cells(session.scene.map, task): task['id']
                      for task in excluded + [task for _, _, task in fresh]}
    geometry = spawn_clearance.SpawnClearance(session.scene.map, config)
    checked = []
    for label, cases in (('diagnostic', diagnostic), ('fresh', fresh)):
        for seed, case, task in cases:
            repair = geometry.repair(task['start'])
            alternate = repair['selected']
            if label == 'fresh' and alternate is not None:
                key = _route_cells(session.scene.map, dict(task, start=alternate['start']))
                if key in original_pairs and original_pairs[key] != task['id']:
                    repair = dict(repair, selected=None, reason='adjusted_route_overlaps_existing_split')
                else:
                    original_pairs[key] = task['id']
            row = dict(repair, split=label, test_seed=seed, case=case, task=task)
            checked.append(row)
            print(json.dumps(dict(row, stage='placement'), allow_nan=False), flush=True)
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(checked, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(output)
    return checked


def choose_pair_cases(checked):
    diagnostics = [row for row in checked if row['split'] == 'diagnostic' and row['selected'] is not None]
    fresh = [row for row in checked if row['split'] == 'fresh' and row['selected'] is not None]
    repaired = [row for row in fresh if row['original']['contact'] or row['original']['fallen']]
    controls = [row for row in fresh if not row['original']['contact'] and not row['original']['fallen']]
    return diagnostics + repaired[:MAX_FRESH_CORRECTIONS] + controls[:1]


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def result_key(row):
    return row['task_id'], row['training_seed'], row['policy_arm'], row['variant']


def run(study, output, previous):
    protocol, primary, primary_hashes, session, primary_policies = load_study_context(study, SpawnSession, KNOWN[0][0])
    first_arm = POLICY_ARMS[0]
    second, second_hashes = load_policy_configs(study, protocol, REPLICATION_SEED)
    configs = {TRAINING_SEED: primary, REPLICATION_SEED: second}
    hashes = {TRAINING_SEED: primary_hashes, REPLICATION_SEED: second_hashes}
    policies = {TRAINING_SEED: primary_policies, REPLICATION_SEED: {
        arm: _new_policy(config, config['local_policy']['checkpoint']) for arm, config in second.items()
    }}
    output.mkdir(parents=True, exist_ok=True)
    checked = placements(study, session, primary[first_arm], output / 'placement-audit.json')
    cases = choose_pair_cases(checked)
    grid = tuple((seed, arm, variant) for seed in TRAINING_SEEDS for arm in POLICY_ARMS for variant in VARIANTS)
    sources = dict(clearance=sha256(Path(spawn_clearance.__file__).read_bytes()).hexdigest(),
                   previous=sha256(previous.read_bytes()).hexdigest())
    spec = dict(cases=cases, grid=grid, configs=configs, hashes=hashes, sources=sources,
                maximum_sim_seconds=protocol['max_sim_seconds'], goal_radius_m=protocol['success_radius_m'])
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    expected = {(entry['task']['id'], *condition) for entry in cases for condition in grid}
    trials = output / 'trials.jsonl'
    stored = read_rows(trials) if trials.exists() else []
    results = {result_key(row): row for row in stored}
    if (len(results) != len(stored) or not set(results) <= expected
            or any(row['protocol_sha256'] != digest for row in stored)):
        raise ValueError('Existing trial rows do not match this experiment')
    known = {(r['task_id'], r['training_seed'], r['policy_arm']): r for r in read_rows(previous)
             if r['variant'] == 'guard_relock'}

    database = session.navigator.database
    _attach_association_caches(database)
    depth_weight = primary[first_arm]['gsnav']['localization']['depth_alignment_weight']
    verify_goal, verify_live = verified_associations(database, depth_weight)
    with patch.object(database, 'localize_goal', verify_goal), patch.object(database, 'localize_frame', verify_live):
        for index, placement in enumerate(cases):
            task, seed, case = (placement[key] for key in ('task', 'test_seed', 'case'))
            offset = index % len(grid)
            for model_seed, arm, variant in grid[offset:] + grid[:offset]:
                key = (task['id'], model_seed, arm, variant)
                if key in results:
                    continue
                start = placement['original' if variant == 'original_spawn' else 'selected']
                reference = known.get(key[:3]) if placement['split'] == 'diagnostic' and variant == 'original_spawn' else None
                events = []
                if reference is not None:
                    if ((reference['start'], reference['goal']) != (start['start'], task['goal'])
                            or reference['checkpoint_sha256'] != hashes[model_seed][arm]
                            or reference['goal_radius_m'] != protocol['success_radius_m']
                            or reference['elapsed_s'] > protocol['max_sim_seconds']):
                        raise ValueError(f'Diagnostic reference changed for {key}')
                    row = dict(reference, previous_protocol_sha256=reference['protocol_sha256'])
                else:
                    def record(event):
                        events.append(dict(event, sim_time_s=session.step_index * session.control_period))

                    config = configs[model_seed][arm]
                    with relock_with_guard(session, config, record):
                        row = _evaluate_case(session, config, policies[model_seed][arm], seed, case,
                                             dict(task, start=start['start']), protocol['max_sim_seconds'])
                    if (session.placement_contact, session.placement_fallen) != (start['contact'], start['fallen']):
                        raise ValueError(f'Actual placement differs from the audit for {key}')
                    row.update(arrival_events=session.arrival_events, intervention_events=events)
                row.update(task_id=task['id'], test_seed=seed, case=case, split=placement['split'],
                           training_seed=model_seed, policy_arm=arm, variant=variant, start=start['start'],
                           original_start=task['start'], goal=task['goal'], placement_contact=start['contact'],
                           placement_fallen=start['fallen'], reused=reference is not None,
                           checkpoint_sha256=hashes[model_seed][arm], protocol_sha256=digest, **protocol['arms'][arm])
                results[key] = row
                _save_progress(trials, results)
                report = {k: value for k, value in row.items() if k not in ('arrival_events', 'intervention_events')}
                print(json.dumps(dict(report, stage='navigation'), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous-controls', type=Path, required=True)
    args = parser.parse_args()
    run(args.study, args.output, args.previous_controls)


if __name__ == '__main__':
    main()
