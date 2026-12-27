"""Compare the baseline with confidence-aware startup localization in Go2 simulation."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import cv2

from evaluate import _attach_association_caches, _evaluate_case, _image_key, _memoize, _save_progress
from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.live_sim import Session
from probe_localization import choose_cases


MAX_POSITION_SIGMA_M = 1.0
RETRY_POSITION_SIGMA_M = 0.25
RETRY_CANDIDATES = 8
RETRY_BUDGET = 48
ARMS = ('baseline', 'verified_startup')


def _require_agreement(estimate, kind):
    if getattr(estimate, 'position_sigma_m', 0.) > MAX_POSITION_SIGMA_M:
        raise ValueError(f'{kind} image association ambiguous across map locations')
    return estimate


def verified_associations(database, depth_weight):
    """Reuse startup matches by image data, and keep in-motion tracking intact."""
    localize_goal = database.localize_goal
    localize_frame = database.localize_frame

    def rgbd_score(estimate):
        return estimate.photometric_mae + depth_weight * estimate.depth_relative_mae

    def verify_goal(rgb, intrinsics):
        return _require_agreement(localize_goal(rgb, intrinsics), 'goal')

    def verify_initial(frame):
        estimate = localize_frame(frame)
        if (getattr(estimate, 'depth_relative_mae', None) is not None
                and estimate.position_sigma_m >= RETRY_POSITION_SIGMA_M):
            try:
                alternate = database.atlas.localize(
                    frame.rgb, frame.K, depth_m=frame.depth_m, valid=frame.valid,
                    candidates=RETRY_CANDIDATES, refinement_evaluations=RETRY_BUDGET,
                )
            except ValueError:
                pass
            else:
                if rgbd_score(alternate) < rgbd_score(estimate):
                    estimate = alternate
        return _require_agreement(estimate, 'initial')

    prepare_goal = _memoize(verify_goal, _image_key)
    prepare_initial = _memoize(verify_initial, lambda frame: _image_key(frame.rgb, frame.depth_m, frame.valid, frame.K))

    def verify_live(frame, *, prior=None):
        if prior is None:
            return prepare_initial(frame)
        return localize_frame(frame, prior=prior)

    return prepare_goal, verify_live


def run(study, output, split):
    protocol = json.loads((study / 'protocol.json').read_text())
    config = load_config(study / '5hz-4frames.json')
    checkpoint = study / 'models' / '5hz-4frames' / '71' / 'policy.pt'
    config['local_policy']['checkpoint'] = str(checkpoint.resolve())
    checkpoint_hash = sha256(checkpoint.read_bytes()).hexdigest()
    cv2.setNumThreads(1)
    session = Session(config, 0, seed=15101)
    if (session.navigator.stopping_radius != protocol['success_radius_m']
            or session.scene.manifest['source_sha256'] != protocol['map_sha256']
            or session.navigator.policy.history.maxlen != 4):
        raise ValueError('Benchmark map, success radius or context differs from the frame-rate study')
    cases = choose_cases(session, study, split)
    database = session.navigator.database
    _attach_association_caches(database)
    depth_weight = config['gsnav']['localization']['depth_alignment_weight']
    verify_goal, verify_live = verified_associations(database, depth_weight)
    spec = dict(config=config, checkpoint_sha256=checkpoint_hash, cases=cases,
                simulation_limit_s=protocol['max_sim_seconds'], sigma_max_m=MAX_POSITION_SIGMA_M,
                sigma_retry_m=RETRY_POSITION_SIGMA_M, candidates=RETRY_CANDIDATES, evaluations=RETRY_BUDGET)
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    expected = {(seed, case, task['id'], arm) for seed, case, task in cases for arm in ARMS}
    results = {}
    if output.exists():
        for line in output.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = row['test_seed'], row['case'], row['task_id'], row['variant']
            if key not in expected or key in results or row['protocol_sha256'] != digest:
                raise ValueError(f'Unexpected existing trial {key}')
            results[key] = row

    output.parent.mkdir(parents=True, exist_ok=True)
    for index, (seed, case, task) in enumerate(cases):
        for arm in ARMS if index % 2 == 0 else ARMS[::-1]:
            key = seed, case, task['id'], arm
            if key in results:
                continue
            started = perf_counter()
            with ExitStack() as patches:
                if arm == 'verified_startup':
                    patches.enter_context(patch.object(database, 'localize_goal', verify_goal))
                    patches.enter_context(patch.object(database, 'localize_frame', verify_live))
                row = _evaluate_case(session, config, session.navigator.policy, seed, case, task,
                                     protocol['max_sim_seconds'])
            row.update(test_seed=seed, case=case, task_id=task['id'], variant=arm,
                       split=split, start=task['start'], goal=task['goal'],
                       checkpoint_sha256=checkpoint_hash, protocol_sha256=digest,
                       total_trial_wall_s=perf_counter() - started)
            results[key] = row
            _save_progress(output, results)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('diagnostic', 'fresh'), required=True)
    args = parser.parse_args()
    run(args.study, args.output, args.split)


if __name__ == '__main__':
    main()
