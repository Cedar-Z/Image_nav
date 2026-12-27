"""Measure simulator-only substitutions for the goal and initial robot pose."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import cv2

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.live_sim import Session
from go2_gs_image_nav.localization import PoseEstimate

from evaluate import _attach_association_caches, _evaluate_case, _save_progress, _verify_context


ARM = '5hz-4frames'
TRAINING_SEED = 71
ROUTES = ((15101, 1), (25101, 1), (35101, 0), (15101, 0), (35101, 1))
VARIANTS = {
    'measured': (False, False),
    'truth_both': (True, True),
    'truth_goal': (True, False),
    'truth_start': (False, True),
}


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def verify_baselines(study, protocol, configs, weights, session):
    cases = [
        (seed, case, task)
        for seed in protocol['test_seeds']
        for case, task in enumerate(session.scene.tasks(seed, protocol['cases_per_seed']))
    ]
    tasks = {(seed, case): task for seed, case, task in cases}
    source = session.scene.manifest['source_sha256']
    if source != protocol['map_sha256']:
        raise ValueError('Study did not use the currently loaded map')
    original_digest = digest(dict(arms=tuple(configs), configs=configs, checkpoints=weights,
                                  cases=cases, max_sim_seconds=protocol['max_sim_seconds'],
                                  map_sha256=source))

    baselines = {}
    for row in read_jsonl(study / 'trials.jsonl'):
        key = row['test_seed'], row['case']
        if row['arm'] != ARM or row['training_seed'] != TRAINING_SEED or key not in ROUTES:
            continue
        task = tasks[key]
        if (key in baselines or row['protocol_sha256'] != original_digest
                or row['checkpoint_sha256'] != weights[ARM][TRAINING_SEED]
                or row['goal_radius_m'] != protocol['success_radius_m']
                or (row['task_id'], row['start'], row['goal']) != (task['id'], task['start'], task['goal'])):
            raise ValueError(f'Baseline trial differs from the verified study at {key}')
        baselines[key] = row
    if set(baselines) != set(ROUTES):
        raise ValueError('Missing baseline trials for the selected routes')
    return tasks, baselines, original_digest


def evaluate_intervention(session, config, policy, seed, case, task, max_seconds, variant):
    goal_truth, start_truth = VARIANTS[variant]
    database = session.navigator.database
    live_matcher = database.localize_frame
    initial_replaced = False

    def startup_match(frame, *, prior=None):
        nonlocal initial_replaced
        if prior is None and session.step_index == 0 and not initial_replaced:
            initial_replaced = True
            return PoseEstimate(session.plant.transform @ session.scene.mount, 0, 0, 0., -1, 0.)
        return live_matcher(frame, prior=prior)

    with ExitStack() as patches:
        if goal_truth:
            mount = session.scene.mount
            height = config['camera']['body_height_m']
            camera = pose(*task['goal'], z=height) @ mount
            estimate = PoseEstimate(camera, 0, 0, 0., -1, 0.)
            patches.enter_context(patch.object(database, 'localize_goal', lambda _rgb, _intrinsics: estimate))
        if start_truth:
            patches.enter_context(patch.object(database, 'localize_frame', startup_match))
        return _evaluate_case(session, config, policy, seed, case, task, max_seconds)


def run(study, output):
    protocol = read_json(study / 'protocol.json')
    models = read_json(study / 'models_summary.json')
    weights = {
        arm: {seed: models[arm][str(seed)]['sha256'] for seed in protocol['training_seeds']}
        for arm in protocol['arms']
    }
    configs = {arm: load_config(study / f'{arm}.json') for arm in protocol['arms']}
    config = deepcopy(configs[ARM])
    checkpoint = study / 'models' / ARM / str(TRAINING_SEED) / 'policy.pt'
    if sha256(checkpoint.read_bytes()).hexdigest() != weights[ARM][TRAINING_SEED]:
        raise ValueError(f'Checkpoint differs from the documented study: {checkpoint}')
    config['local_policy']['checkpoint'] = str(checkpoint.resolve())
    if config['local_policy']['stopping_radius_m'] != protocol['success_radius_m']:
        raise ValueError('Stopping radius differs from the original benchmark')

    cv2.setNumThreads(1)
    session = Session(config, 0, seed=ROUTES[0][0])
    policy = session.navigator.policy
    _verify_context(config, policy)
    _attach_association_caches(session.navigator.database)
    tasks, baselines, original_digest = verify_baselines(study, protocol, configs, weights, session)
    protocol_hash = digest(dict(version=1, original=original_digest, arm=ARM,
                                training_seed=TRAINING_SEED, routes=ROUTES, variants=VARIANTS))

    records = {}
    if output.exists():
        for row in read_jsonl(output):
            route = row['test_seed'], row['case']
            variant = row['intervention']
            key = (*route, variant)
            if (key in records or route not in baselines or variant not in VARIANTS
                    or row['diagnostic_protocol_sha256'] != protocol_hash):
                raise ValueError(f'Unexpected or duplicate diagnostic row: {key}')
            records[key] = row

    output.parent.mkdir(parents=True, exist_ok=True)
    for seed, case in ROUTES:
        task = tasks[seed, case]
        baseline = baselines[seed, case]
        for variant, (goal_truth, start_truth) in VARIANTS.items():
            key = seed, case, variant
            if key in records:
                continue
            row = dict(baseline)
            if variant != 'measured':
                row.update(evaluate_intervention(session, config, policy, seed, case, task,
                                                 protocol['max_sim_seconds'], variant))
            row.update(intervention=variant, diagnosis_only=True, truth_goal_pose=goal_truth,
                       truth_start_pose=start_truth, baseline_reused=variant == 'measured',
                       diagnostic_protocol_sha256=protocol_hash)
            records[key] = row
            _save_progress(output, records)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True, help='completed frame-rate study directory')
    parser.add_argument('--output', type=Path, required=True, help='diagnostic results JSONL file')
    args = parser.parse_args()
    run(args.study, args.output)


if __name__ == '__main__':
    main()
