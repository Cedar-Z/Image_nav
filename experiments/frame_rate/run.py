"""Run the paired 5 Hz / 10 Hz Go2 sensor-rate experiment from the repo root."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import torch

from go2_gs_image_nav.configuration import load_config, NAVIGATION_POLICY
from go2_gs_image_nav.gsnav.collect import collect, validate_tasks, COLLECTOR_SHA
from go2_gs_image_nav.gsnav.train import main as train


ARMS = {'5hz-4frames': [5, 4], '10hz-7frames': [10, 7]}
TRAINING_SEEDS = [71, 72, 73]
TEST_SEEDS = [15101, 25101, 35101]
CASES_PER_SEED = 4
STEPS = 500
MAX_SIM_SECONDS = 45
SPLITS = {'train': 'training_seed', 'validation': 'validation_seed'}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def lock_json(path, data):
    if not path.exists():
        write_json(path, data)
    elif read_json(path) != data:
        raise ValueError(f'Experiment inputs changed for {path}; use a new output directory')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_path(output, arm, split):
    return output / 'data' / arm / split


def model_path(output, arm, seed):
    return output / 'models' / arm / str(seed)


def fingerprint(manifest):
    # Identical to gsnav.train.Replay for a single input directory.
    return hashlib.sha256(json.dumps([manifest], sort_keys=True).encode()).hexdigest()


def pin_original_tasks(protocol, baseline, dataset_dir, output):
    from evaluate import _held_out_cases, _route_cells
    from go2_gs_image_nav.gsnav.scene import Scene

    policy = torch.load(NAVIGATION_POLICY, map_location='cpu', weights_only=False)
    scene = Scene(baseline)
    saved = []
    for split, spec in protocol['datasets'].items():
        path = dataset_dir / split / 'manifest.json'
        manifest = read_json(path)
        key = 'data_fingerprint' if split == 'train' else 'validation_fingerprint'
        if (manifest['split'] != split or manifest['seed'] != spec['seed']
                or manifest['source_sha256'] != protocol['map_sha256']
                or fingerprint(manifest) != policy[key]):
            raise ValueError(f'Original policy and {split} manifest do not agree')
        tasks = [entry['task'] for entry in manifest['episodes']]
        validate_tasks(tasks, spec['seed'], spec['episodes'])
        spec.update(tasks=tasks, manifest_sha256=digest(path))
        saved.extend(tasks)
    if len({_route_cells(scene.map, task) for task in saved}) != len(saved):
        raise ValueError('Original training or validation routes repeat an endpoint pair')
    cases = _held_out_cases(scene, protocol['test_seeds'], protocol['cases_per_seed'],
                            {task['id'] for task in saved}, saved)
    lock_json(output / 'held_out_routes.json', [
        dict(test_seed=seed, case=i, **task) for seed, i, task in cases
    ])
    protocol.update(original_policy_sha256=digest(NAVIGATION_POLICY), collector_sha256=COLLECTOR_SHA,
                    held_out_sha256=digest(output / 'held_out_routes.json'))


def collect_datasets(output, configs, protocol):
    cv2.setNumThreads(1)
    tasks = {}
    messages = {}
    for arm, path in configs.items():
        config = load_config(path)
        messages[arm] = {}
        for split, spec in protocol['datasets'].items():
            directory = dataset_path(output, arm, split)
            manifest_path = directory / 'manifest.json'
            print(f'{arm} collecting {split}', flush=True)
            manifest = read_json(manifest_path) if manifest_path.exists() else collect(
                config, directory, seed=spec['seed'], episodes=spec['episodes'], split=split,
                tasks=spec.get('tasks')
            )
            entries = manifest['episodes']
            if (manifest['seed'] != spec['seed'] or len(entries) != spec['episodes']
                    or manifest['split'] != split or manifest['model_spec'] != config['gsnav']['model']
                    or manifest['source_sha256'] != protocol['map_sha256']):
                raise ValueError(f'Unexpected dataset manifest at {manifest_path}')
            arm_tasks = [entry['task'] for entry in entries]
            if 'tasks' in spec and (arm_tasks != spec['tasks'] or
                                    manifest['collector_source_sha256'] != protocol['collector_sha256']):
                raise ValueError(f'Data do not match the locked A/B study at {manifest_path}')
            if tasks.setdefault(split, arm_tasks) != arm_tasks:
                raise ValueError(f'Collection tasks differ across arms for {split}')
            messages[arm][split] = {
                'episodes': len(entries),
                'frames': manifest['frames'],
                'expert_reached': sum(entry['expert_reached'] for entry in entries),
                'contact': sum(entry['contact'] for entry in entries),
                'manifest_sha256': digest(manifest_path),
            }
    write_json(output / 'collection_summary.json', messages)


def train_models(output, configs, protocol):
    for arm, config_path in configs.items():
        for seed in protocol['training_seeds']:
            directory = model_path(output, arm, seed)
            arguments = [
                '--config', str(config_path),
                '--data', str(dataset_path(output, arm, 'train')),
                '--validation', str(dataset_path(output, arm, 'validation')),
                '--output', str(directory), '--steps', str(protocol['steps']), '--seed', str(seed),
            ]
            latest = directory / 'last.pt'
            if latest.exists():
                state = torch.load(latest, map_location='cpu', weights_only=False)
                if state['configuration'] != load_config(config_path):
                    raise ValueError(f'Unexpected training configuration at {latest}')
                if state['step'] == protocol['steps'] and (directory / 'policy.pt').is_file():
                    continue
                arguments += ['--resume', str(latest)]
            print(f'{arm} training seed {seed}', flush=True)
            train(arguments)
            torch.cuda.empty_cache()


def verify_models(output, configs, protocol):
    checkpoints = {
        arm: {seed: model_path(output, arm, seed) / 'policy.pt' for seed in protocol['training_seeds']}
        for arm in configs
    }
    model_summary = {}
    for arm, arm_checkpoints in checkpoints.items():
        model_summary[arm] = {}
        for seed, path in arm_checkpoints.items():
            state = torch.load(path, map_location='cpu', weights_only=False)
            config = load_config(configs[arm])
            report = read_json(path.parent / 'training_report.json')
            if (state['configuration'] != config or state['model_spec']['context'] != ARMS[arm][1]
                    or int(state['training_args']['seed']) != seed or state.get('initialization') is not None
                    or report['step'] != protocol['steps'] or report['best_loss'] != state['best_validation']):
                raise ValueError(f'Unexpected trained policy at {path}')
            model_summary[arm][str(seed)] = {
                'selected_step': state['step'], 'validation_loss': state['best_validation'],
                'sha256': digest(path), 'final_training_report': report,
            }
            if 'original_policy_sha256' in protocol:
                for split, field in [('train', 'data_fingerprint'), ('validation', 'validation_fingerprint')]:
                    manifest = read_json(dataset_path(output, arm, split) / 'manifest.json')
                    if (fingerprint(manifest) != state[field] or
                            [e['task'] for e in manifest['episodes']] != protocol['datasets'][split]['tasks']):
                        raise ValueError(f'{path} was not trained on the pinned {split} tasks')
                    model_summary[arm][str(seed)][field] = state[field]
    lock_json(output / 'models_summary.json', model_summary)
    return checkpoints


def evaluate_models(output, configs, protocol, checkpoints):
    from evaluate import evaluate_experiment
    from summarize import summarize

    excluded = [
        entry['task']
        for split in SPLITS
        for entry in read_json(dataset_path(output, next(iter(configs)), split) / 'manifest.json')['episodes']
    ]
    trials = output / 'trials.jsonl'
    rows = evaluate_experiment(
        configs, checkpoints, trials, protocol['test_seeds'], protocol['cases_per_seed'],
        protocol['max_sim_seconds'], {task['id'] for task in excluded}, excluded_tasks=excluded,
    )
    result = summarize(rows)
    expected_pairs = len(protocol['training_seeds']) * len(protocol['test_seeds']) * protocol['cases_per_seed']
    if (result['paired']['overall']['matched_runs'] != expected_pairs
            or any(result['paired']['unmatched_runs'].values())):
        raise ValueError('Incomplete paired evaluation')
    write_json(output / 'summary.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ab-tasks', action='store_true',
                        help='Replay the exact training and validation tasks of the bundled A/B policy')
    parser.add_argument('--stage', choices=('all', 'collect-train', 'evaluate'), default='all')
    args = parser.parse_args()
    repo = Path.cwd()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_path = repo / 'config' / 'baseline.json'
    baseline = load_config(config_path)
    dataset_dir = repo / 'assets' / 'gsnav' / 'training'
    protocol = {
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
        'baseline_config_sha256': digest(config_path),
        'map_sha256': read_json(Path(baseline['prepared']) / 'manifest.json')['source_sha256'],
        'arms': {arm: {'sensor_hz': hz, 'context_frames': context} for arm, (hz, context) in ARMS.items()},
        'history_seconds': 0.6,
        'datasets': {
            split: {'seed': baseline['gsnav']['sampling'][key],
                    'episodes': len(read_json(dataset_dir / split / 'manifest.json')['episodes'])}
            for split, key in SPLITS.items()
        },
        'training_seeds': TRAINING_SEEDS,
        'steps': STEPS,
        'batch_size': baseline['gsnav']['training']['batch_size'],
        'test_seeds': TEST_SEEDS,
        'cases_per_seed': CASES_PER_SEED,
        'max_sim_seconds': MAX_SIM_SECONDS,
        'success_radius_m': baseline['local_policy']['stopping_radius_m'],
    }
    if args.ab_tasks:
        pin_original_tasks(protocol, baseline, dataset_dir, output)
    lock_json(output / 'protocol.json', protocol)
    configs = {}
    for arm, (hz, context) in ARMS.items():
        config = deepcopy(baseline)
        config['rates']['sensor_hz'] = hz
        config['gsnav']['model']['context'] = context
        configs[arm] = output / f'{arm}.json'
        lock_json(configs[arm], config)
    if args.stage in ('all', 'collect-train'):
        collect_datasets(output, configs, protocol)
        train_models(output, configs, protocol)
    checkpoints = verify_models(output, configs, protocol)
    if args.stage in ('all', 'evaluate'):
        evaluate_models(output, configs, protocol, checkpoints)


if __name__ == '__main__':
    main()
