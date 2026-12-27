"""Compare terminal RGB-D tracking against the baseline at both sensor rates."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from evaluate import _attach_association_caches, _evaluate_case, _held_out_cases, _new_policy, _save_progress, _shared_config
from go2_gs_image_nav.configuration import load_config
from probe_localization import EXCLUDED_SEEDS, FRESH_CASES, FRESH_SEEDS
from trial_arrival import ArrivalSession, DIAGNOSTIC, POLICY_ARMS, TEST_CASES, TEST_SEEDS, TRAINING_SEED
from trial_localization import verified_associations
import terminal_rgbd


RADIUS_M = 1.0
VARIANTS = ('baseline', 'terminal_rgbd')
UNSEEN_SEEDS = (85101, 95101)
UNSEEN_CASES = 3


class TrackingSession(ArrivalSession):
    def reset(self):
        self.tracking_events = []
        super().reset()

    def capture(self):
        super().capture()
        self.capture_truth_xy = self.plant.xyyaw[:2].tolist()

    def near_goal(self):
        goal = self.navigator.goal.navigation_position_xy
        return np.linalg.norm(self.navigator.tracker.x[:2] - goal) <= RADIUS_M

    def record_match(self, data):
        self.tracking_events.append(dict(data, frame_id=self.frame.frame_id,
                                         truth_xy=self.capture_truth_xy,
                                         query_time_s=self.step_index * self.control_period))


def route_cases(study, scene, split):
    if split == 'diagnostic':
        return [(seed, case, scene.tasks(seed, case + 1)[case]) for seed, case in DIAGNOSTIC]
    excluded = [task for seed in (*EXCLUDED_SEEDS, *FRESH_SEEDS) for task in scene.tasks(seed, FRESH_CASES)]
    excluded.extend(task for seed in TEST_SEEDS for task in scene.tasks(seed, TEST_CASES))
    for name in ('train', 'validation'):
        for arm in POLICY_ARMS:
            path = study / 'data' / arm / name / 'manifest.json'
            excluded.extend(entry['task'] for entry in json.loads(path.read_text())['episodes'])
    return _held_out_cases(scene, UNSEEN_SEEDS, UNSEEN_CASES, {task['id'] for task in excluded}, excluded)


def load_policy_configs(study, protocol, training_seed):
    model_reports = json.loads((study / 'models_summary.json').read_text())
    configs = {}
    hashes = {}
    for arm in POLICY_ARMS:
        config = load_config(study / f'{arm}.json')
        rates = protocol['arms'][arm]
        checkpoint = study / 'models' / arm / str(training_seed) / 'policy.pt'
        digest = sha256(checkpoint.read_bytes()).hexdigest()
        if (digest != model_reports[arm][str(training_seed)]['sha256']
                or config['rates']['sensor_hz'] != rates['sensor_hz']
                or config['gsnav']['model']['context'] != rates['context_frames']):
            raise ValueError(f'Model or sampling configuration changed for {arm}')
        config['local_policy']['checkpoint'] = str(checkpoint.resolve())
        configs[arm] = config
        hashes[arm] = digest
    return configs, hashes


def load_study_context(study, session_type, seed, training_seed=TRAINING_SEED):
    protocol = json.loads((study / 'protocol.json').read_text())
    configs, hashes = load_policy_configs(study, protocol, training_seed)
    first_arm, second_arm = POLICY_ARMS
    if _shared_config(configs[first_arm]) != _shared_config(configs[second_arm]):
        raise ValueError('Expected the same configurations apart from frame rate, history and weights')

    cv2.setNumThreads(1)
    session = session_type(configs[first_arm], 0, seed=seed)
    session.stop_rule = 'baseline'
    policies = {first_arm: session.navigator.policy}
    policies[second_arm] = _new_policy(configs[second_arm], configs[second_arm]['local_policy']['checkpoint'])
    if (session.navigator.stopping_radius != protocol['success_radius_m']
            or session.scene.manifest['source_sha256'] != protocol['map_sha256']
            or policies[first_arm].history.maxlen != protocol['arms'][first_arm]['context_frames']):
        raise ValueError('Unexpected map, stopping radius, or baseline history context')
    return protocol, configs, hashes, session, policies


def run(study, output, split, recovery_only):
    protocol, configs, hashes, session, policies = load_study_context(study, TrackingSession, DIAGNOSTIC[0][0])
    first_arm = POLICY_ARMS[0]
    cases = route_cases(study, session.scene, split)
    variants = ('terminal_rgbd_recovery',) if recovery_only else VARIANTS
    conditions = tuple((arm, variant) for arm in POLICY_ARMS for variant in variants)
    method_hash = sha256(Path(terminal_rgbd.__file__).read_bytes()).hexdigest()
    trial_spec = dict(variants=conditions, configs=configs, checkpoint_hashes=hashes, cases=cases,
                      tracking_radius_m=RADIUS_M, matcher_sha256=method_hash, map_sha256=protocol['map_sha256'],
                      maximum_sim_seconds=protocol['max_sim_seconds'])
    protocol_hash = sha256(json.dumps(trial_spec, sort_keys=True).encode()).hexdigest()
    expected = {(seed, case, task['id'], arm, variant) for seed, case, task in cases for arm, variant in conditions}
    results = {}
    if output.exists():
        for line in output.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = row['test_seed'], row['case'], row['task_id'], row['policy_arm'], row['variant']
            if key not in expected or key in results or row['protocol_sha256'] != protocol_hash:
                raise ValueError(f'Unexpected existing trial {key}')
            results[key] = row

    output.parent.mkdir(parents=True, exist_ok=True)
    database = session.navigator.database
    _attach_association_caches(database)
    depth_weight = configs[first_arm]['gsnav']['localization']['depth_alignment_weight']
    verify_goal, verify_live = verified_associations(database, depth_weight)
    with patch.object(database, 'localize_goal', verify_goal), patch.object(database, 'localize_frame', verify_live):
        tracking_match = terminal_rgbd.make_terminal_localizer(
            database, session.scene.renderer, session.scene.mount, session.near_goal, session.record_match,
            recovery_only=recovery_only,
        )
        for index, (seed, case, task) in enumerate(cases):
            offset = index % len(conditions)
            for arm, variant in conditions[offset:] + conditions[:offset]:
                key = seed, case, task['id'], arm, variant
                if key in results:
                    continue
                localize = verify_live if variant == 'baseline' else tracking_match
                with patch.object(database, 'localize_frame', localize):
                    row = _evaluate_case(session, configs[arm], policies[arm], seed, case, task,
                                         protocol['max_sim_seconds'])
                row.update(test_seed=seed, case=case, task_id=task['id'], start=task['start'], goal=task['goal'],
                           split=split, policy_arm=arm, variant=variant, training_seed=TRAINING_SEED,
                           checkpoint_sha256=hashes[arm], protocol_sha256=protocol_hash, matcher_sha256=method_hash,
                           tracking_events=session.tracking_events, arrival_events=session.arrival_events,
                           **protocol['arms'][arm])
                results[key] = row
                _save_progress(output, results)
                record = {k: value for k, value in row.items() if k not in ('tracking_events', 'arrival_events')}
                print(json.dumps(dict(record, tracking_queries=len(session.tracking_events)), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('diagnostic', 'fresh'), required=True)
    parser.add_argument('--recovery-only', action='store_true')
    args = parser.parse_args()
    run(args.study, args.output, args.split, args.recovery_only)


if __name__ == '__main__':
    main()
