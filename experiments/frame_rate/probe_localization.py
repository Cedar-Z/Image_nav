"""Compare startup image associations on identical simulated observations."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from evaluate import _held_out_cases, _select_preset_goal
from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.geometry import inverse, wrap
from go2_gs_image_nav.gsnav.live_sim import Session


DIAGNOSTIC = ((15101, 1), (25101, 1), (35101, 0), (15101, 0), (35101, 1))
EXCLUDED_SEEDS = (15101, 25101, 35101)
FRESH_SEEDS = (45101, 55101)
FRESH_CASES = 4


def measure(query, truth_xy, camera_to_body=None, truth_yaw=None):
    started = perf_counter()
    try:
        estimate = query()
    except ValueError as error:
        return {'rejected': str(error), 'wall_s': perf_counter() - started}

    transform = estimate.T_navigation_camera
    if camera_to_body is not None:
        transform = transform @ camera_to_body
    result = {
        'error_m': float(np.linalg.norm(transform[:2, 3] - truth_xy)),
        'xy': transform[:2, 3].tolist(),
        'method': getattr(estimate, 'method', 'sparse_pnp'),
        'inliers': estimate.inliers,
        'photo_mae': getattr(estimate, 'photometric_mae', None),
        'depth_log_mae': getattr(estimate, 'depth_relative_mae', None),
        'position_sigma_m': getattr(estimate, 'position_sigma_m', None),
        'wall_s': perf_counter() - started,
    }
    if truth_yaw is not None:
        yaw = np.arctan2(transform[1, 0], transform[0, 0])
        result['yaw_error_deg'] = float(abs(np.degrees(wrap(yaw - truth_yaw))))
    return result


def fixed_observations(session, seed, case, task):
    session.seed = seed + case
    session.sensors.seed = session.seed
    session.plant.start = np.asarray(task['start'], dtype=float)
    session.epoch = 0
    session.reset()
    _select_preset_goal(session, task)
    session.reset_navigation()
    session.capture()
    return session.frame


def choose_cases(session, study, split):
    if split == 'diagnostic':
        return [(seed, case, session.scene.tasks(seed, case + 1)[case]) for seed, case in DIAGNOSTIC]
    excluded = [task for seed in EXCLUDED_SEEDS for task in session.scene.tasks(seed, 4)]
    for split in ('train', 'validation'):
        manifest = study / 'data' / '5hz-4frames' / split / 'manifest.json'
        excluded.extend(entry['task'] for entry in json.loads(manifest.read_text())['episodes'])
    return _held_out_cases(session.scene, FRESH_SEEDS, FRESH_CASES, {task['id'] for task in excluded}, excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('diagnostic', 'fresh'), default='diagnostic')
    args = parser.parse_args()
    config = load_config(args.study / '5hz-4frames.json')
    config['local_policy']['checkpoint'] = str(args.study / 'models' / '5hz-4frames' / '71' / 'policy.pt')
    cv2.setNumThreads(1)
    session = Session(config, 0, seed=15101)
    database = session.navigator.database
    camera_to_body = inverse(session.scene.mount)
    cases = choose_cases(session, args.study, args.split)
    with args.output.open('x', encoding='utf-8') as output:
        for seed, case, task in cases:
            frame = fixed_observations(session, seed, case, task)
            robot = session.plant.xyyaw
            goal_query = session.goal_rgb, session.goal_K
            for kind, original, alternative, truth, mount, yaw in (
                ('goal', lambda: database.localize_goal(*goal_query),
                 lambda: database.atlas.localize(*goal_query, candidates=8, refinement_evaluations=48),
                 session.goal_marker, None, None),
                ('initial', lambda: database.localize_frame(frame),
                 lambda: database.atlas.localize(frame.rgb, frame.K, depth_m=frame.depth_m, valid=frame.valid,
                                                candidates=8, refinement_evaluations=48),
                 robot[:2], camera_to_body, robot[2]),
            ):
                row = {
                    'test_seed': seed, 'case': case, 'task_id': task['id'], 'kind': kind,
                    'rgb_sha256': hashlib.sha256((goal_query[0] if kind == 'goal' else frame.rgb).tobytes()).hexdigest(),
                    'baseline': measure(original, truth, mount, yaw),
                    'global_atlas_8x48': measure(alternative, truth, mount, yaw),
                }
                line = json.dumps(row, ensure_ascii=False, allow_nan=False)
                print(line, file=output, flush=True)
                print(line, flush=True)


if __name__ == '__main__':
    main()
