"""Compare a live depth veto with the map guard after collision-checked placement."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from evaluate import _attach_association_caches, _evaluate_case, _new_policy, _save_progress
from trial_arrival import POLICY_ARMS, TRAINING_SEED
from trial_guard_recovery import REPLICATION_SEED
from trial_localization import verified_associations
from trial_rgbd_tracking import load_policy_configs, load_study_context
from trial_spawn_clearance import SpawnSession, read_rows, result_key

import action_guard
import visual_relock


FRESH = ((145101, 1), (155101, 0), (175101, 0))
VARIANTS = ('map_guard', 'map_and_depth_guard')


class ContactSession(SpawnSession):
    def reset(self):
        super().reset()
        self.first_contact_s = None

    def tick(self):
        previously_in_contact = self.plant.contact
        super().tick()
        if not previously_in_contact and self.plant.contact and self.first_contact_s is None:
            self.first_contact_s = self.step_index * self.control_period


@contextmanager
def navigation_guard(session, config, record, *, depth_guard):
    with visual_relock.visual_relock(session, config, record), action_guard.action_guard(
        session, config, record, depth_guard=depth_guard,
    ):
        yield


def run(study, placement, output):
    audit = json.loads((placement / 'placement-audit.json').read_text(encoding='utf-8'))
    earlier = [row for row in read_rows(placement / 'trials.jsonl') if row['variant'] == 'clear_spawn']
    controls = {(row['task_id'], row['training_seed'], row['policy_arm']): row for row in earlier}
    tested_ids = {row['task_id'] for row in earlier}
    corrected = [row for row in audit if row['task']['id'] in tested_ids and row['original']['contact']]
    fresh = [row for row in audit if (row['test_seed'], row['case']) in FRESH]
    if len(corrected) != 3 or len(fresh) != len(FRESH) or any(row['task']['id'] in tested_ids for row in fresh):
        raise ValueError('The placement study does not contain the expected matched routes')
    cases = [('repaired', row) for row in corrected] + [('fresh', row) for row in fresh]
    for _, row in cases:
        if row['selected'] is None or row['selected']['contact'] or row['selected']['fallen']:
            raise ValueError('Depth guard experiment requires a verified clear placement')

    protocol, first, hashes, session, models = load_study_context(study, ContactSession, corrected[0]['test_seed'])
    second, second_hashes = load_policy_configs(study, protocol, REPLICATION_SEED)
    seed_configs = {TRAINING_SEED: first, REPLICATION_SEED: second}
    seed_hashes = {TRAINING_SEED: hashes, REPLICATION_SEED: second_hashes}
    runners = {TRAINING_SEED: models, REPLICATION_SEED: {
        arm: _new_policy(config, config['local_policy']['checkpoint']) for arm, config in second.items()
    }}
    conditions = tuple((seed, arm, variant) for seed in seed_configs for arm in POLICY_ARMS for variant in VARIANTS)
    sources = {module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
               for module in (action_guard, visual_relock)}
    sources['placement_trials'] = sha256((placement / 'trials.jsonl').read_bytes()).hexdigest()
    spec = dict(cases=cases, conditions=conditions, checkpoints=seed_hashes, sources=sources,
                configs=seed_configs, maximum_sim_seconds=protocol['max_sim_seconds'])
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    expected = {(entry['task']['id'], *condition) for _, entry in cases for condition in conditions}
    stored = read_rows(output) if output.exists() else []
    results = {result_key(row): row for row in stored}
    if (len(results) != len(stored) or not set(results) <= expected
            or any(row['protocol_sha256'] != digest for row in stored)):
        raise ValueError('Existing depth guard trial records differ from this experiment')

    output.parent.mkdir(parents=True, exist_ok=True)
    database = session.navigator.database
    _attach_association_caches(database)
    depth_weight = first[POLICY_ARMS[0]]['gsnav']['localization']['depth_alignment_weight']
    goal_match, live_match = verified_associations(database, depth_weight)
    with patch.object(database, 'localize_goal', goal_match), patch.object(database, 'localize_frame', live_match):
        for index, (split, entry) in enumerate(cases):
            task = dict(entry['task'], start=entry['selected']['start'])
            offset = index % len(conditions)
            for seed, arm, variant in conditions[offset:] + conditions[:offset]:
                key = task['id'], seed, arm, variant
                if key in results:
                    continue
                reference = controls.get(key[:3]) if split == 'repaired' and variant == 'map_guard' else None
                events = []
                if reference is None:
                    def record(event):
                        events.append(dict(event, sim_time_s=session.step_index * session.control_period))

                    config = seed_configs[seed][arm]
                    with navigation_guard(session, config, record, depth_guard=variant == 'map_and_depth_guard'):
                        row = _evaluate_case(session, config, runners[seed][arm], entry['test_seed'], entry['case'],
                                             task, protocol['max_sim_seconds'])
                    if session.placement_contact or session.placement_fallen:
                        raise ValueError('Unexpected contact or fall at a verified placement')
                    row.update(placement_contact=False, first_contact_s=session.first_contact_s,
                               intervention_events=events, arrival_events=session.arrival_events)
                else:
                    if ((reference['start'], reference['goal']) != (task['start'], task['goal'])
                            or reference['placement_contact'] or reference['checkpoint_sha256'] != seed_hashes[seed][arm]
                            or reference['goal_radius_m'] != protocol['success_radius_m']):
                        raise ValueError(f'Original map guard control differs at {key}')
                    row = dict(reference, previous_protocol_sha256=reference['protocol_sha256'])
                row.update(task_id=task['id'], test_seed=entry['test_seed'], case=entry['case'], split=split,
                           training_seed=seed, policy_arm=arm, variant=variant, start=task['start'], goal=task['goal'],
                           reused=reference is not None, checkpoint_sha256=seed_hashes[seed][arm],
                           protocol_sha256=digest, intervention_sources=sources, **protocol['arms'][arm])
                results[key] = row
                _save_progress(output, results)
                brief = {k: v for k, v in row.items() if k not in ('intervention_events', 'arrival_events')}
                print(json.dumps(brief, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--placement-study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.study, args.placement_study, args.output)


if __name__ == '__main__':
    main()
