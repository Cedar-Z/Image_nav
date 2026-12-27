"""Compare depth-based startup pose recovery on matched 5 Hz and 10 Hz routes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from evaluate import (_attach_association_caches, _evaluate_case, _held_out_cases, _image_key, _memoize,
                      _new_policy, _route_cells, _save_progress, _select_preset_goal)
from go2_gs_image_nav.geometry import inverse
from goal_second_view import match_with_second_view
from probe_localization import EXCLUDED_SEEDS, FRESH_CASES, FRESH_SEEDS, fixed_observations, measure
from spawn_clearance import SpawnClearance
from trial_arrival import POLICY_ARMS, TEST_CASES, TEST_SEEDS, TRAINING_SEED
from trial_goal_recovery import FRESH_GOAL_SEEDS, GOALS_PER_SEED
from trial_guard_recovery import CASES_PER_SEED, FRESH_TEST_SEEDS, REPLICATION_SEED, relock_with_guard
from trial_localization import verified_associations
from trial_navigation_variants import ROUTES_PER_SEED, TEST_ROUTE_SEEDS
from trial_rgbd_tracking import UNSEEN_CASES, UNSEEN_SEEDS, load_policy_configs, load_study_context
from trial_second_goal_view import YAW_OFFSET_RAD, second_image
from trial_spawn_clearance import PROBE_CASES, PROBE_SEEDS, SpawnSession, read_rows, result_key

from startup_rgbd import StartupRGBD
import startup_rgbd


DIAGNOSTIC = ((65101, 0), (105101, 0), (155101, 0), (135101, 0), (25101, 1))
DOUBLE_GOAL = {(65101, 0), (105101, 0)}
DIAGNOSTIC_RUNS = DOUBLE_GOAL | {(155101, 0)}
FRESH_STARTUP_SEEDS = (205101, 215101)
FRESH_COUNT = 4
VARIANTS = ('original_startup', 'depth_startup_recovery')
REFINEMENT_SEEDS = (225101, 235101, 245101)
REFINEMENT_VARIANTS = ('depth_index_baseline', 'joint_retrieval_refinement')


def frame_key(frame):
    return _image_key(frame.rgb, frame.depth_m, frame.valid, frame.K, frame.T_odometry_base)


def rewrite_tasks(study, session, config, *, refine=False):
    scene = session.scene
    exclusions = (((*EXCLUDED_SEEDS, *FRESH_SEEDS), FRESH_CASES), (TEST_SEEDS, TEST_CASES),
                  (UNSEEN_SEEDS, UNSEEN_CASES), (TEST_ROUTE_SEEDS, ROUTES_PER_SEED),
                  (FRESH_TEST_SEEDS, CASES_PER_SEED + 1), (PROBE_SEEDS, PROBE_CASES),
                  (FRESH_GOAL_SEEDS, GOALS_PER_SEED))
    if refine:
        exclusions += ((FRESH_STARTUP_SEEDS, FRESH_COUNT),)
    excluded = [task for seeds, count in exclusions for seed in seeds for task in scene.tasks(seed, count)]
    for arm in POLICY_ARMS:
        for purpose in ('train', 'validation'):
            folder = study / 'data' / arm / purpose
            excluded.extend(row['task'] for row in json.loads((folder / 'manifest.json').read_text())['episodes'])
    seeds = REFINEMENT_SEEDS if refine else FRESH_STARTUP_SEEDS
    fresh = _held_out_cases(scene, seeds, FRESH_COUNT, {t['id'] for t in excluded}, excluded)
    diagnostic = [(seed, case, scene.tasks(seed, case + 1)[case]) for seed, case in DIAGNOSTIC]
    pairs = {_route_cells(scene.map, task): task['id'] for task in excluded + [t for _, _, t in fresh]}
    geometry = SpawnClearance(scene.map, config)
    cases = []
    for split, routes in (('diagnostic', diagnostic), ('fresh', fresh)):
        for seed, case, task in routes:
            adjusted = geometry.repair(task['start'])['selected']
            if adjusted is not None and split == 'fresh':
                pair = _route_cells(scene.map, dict(task, start=adjusted['start']))
                if pairs.get(pair, task['id']) != task['id']:
                    adjusted = None
                else:
                    pairs[pair] = task['id']
            cases.append(dict(split=split, test_seed=seed, case=case, task=task, placement=adjusted))
    return cases


def pick_hard_views(cases, session, config, output):
    """Select new startup views by observable texture before running either locator."""
    rates = config['rates']
    session.sensor_interval = round(rates['control_hz'] / rates['sensor_hz'])
    features = session.navigator.database.sparse.features
    counts = []
    for entry in cases:
        if entry['split'] != 'fresh' or entry['placement'] is None:
            continue
        task = dict(entry['task'], start=entry['placement']['start'])
        frame = fixed_observations(session, entry['test_seed'], entry['case'], task)
        points, _ = features.extract(frame.rgb)
        counts.append(dict(entry, texture_keypoints=len(points)))
    ranked = sorted(counts, key=lambda row: (row['texture_keypoints'], row['test_seed'], row['case']))
    used = {row['task']['id'] for row in ranked[:6] + ranked[-1:]}
    audit = [dict(row, probe_selected=row['task']['id'] in used) for row in counts]
    output.write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(stage='texture_screen', candidates=len(audit), selected=len(used),
                          keypoint_counts=[row['texture_keypoints'] for row in ranked]), allow_nan=False), flush=True)
    return [row for row in cases if row['split'] == 'diagnostic'] + [row for row in audit if row['probe_selected']]


def saved_rejection_cache(previous):
    cache = {}
    rows = json.loads((previous / 'startup-probes.json').read_text(encoding='utf-8'))
    for row in rows:
        if 'frame_sha256' not in row or 'rejected' not in row['baseline']:
            continue
        failure = row['baseline']['rejected'], (row.get('fallback') or {}).get('rejected')
        if cache.setdefault(row['frame_sha256'], failure) != failure:
            raise ValueError('Prior startup decisions differ for identical image and odometry inputs')
    return cache


def prior_navigation(previous):
    return {(row['task_id'], row['training_seed'], row['policy_arm']): row
            for row in read_rows(previous / 'navigation-trials.jsonl')
            if row['split'] == 'diagnostic' and row['variant'] == 'depth_startup_recovery'}


def verify_frames(cases, session, configs, original, recovery, destination):
    probes = []
    camera_to_base = inverse(session.scene.mount)
    for entry in cases:
        if entry['placement'] is None:
            probes.append(dict(entry, reason='no verified placement'))
            continue
        task = dict(entry['task'], start=entry['placement']['start'])
        for arm, config in configs.items():
            rates = config['rates']
            session.sensor_interval = round(rates['control_hz'] / rates['sensor_hz'])
            frame = fixed_observations(session, entry['test_seed'], entry['case'], task)
            base = session.plant.xyyaw
            baseline_result = measure(lambda: original(frame), base[:2], camera_to_base, base[2])
            fallback_result = None if 'error_m' in baseline_result else measure(
                lambda: recovery(frame), base[:2], camera_to_base, base[2],
            )
            digest = sha256(repr(frame_key(frame)).encode()).hexdigest()
            row = dict(entry, policy_arm=arm, sensor_hz=rates['sensor_hz'], frame_sha256=digest,
                       baseline=baseline_result, fallback=fallback_result)
            probes.append(row)
            print(json.dumps(dict(row, stage='startup_probe'), allow_nan=False), flush=True)
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(probes, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(destination)
    return probes


def choose_runs(probes, session, original_goal):
    by_case = {}
    for row in probes:
        if row['placement'] is not None:
            by_case.setdefault((row['test_seed'], row['case']), []).append(row)
    selected = []
    rejected = accepted = 0
    for key, observations in by_case.items():
        case = observations[0]
        if case['split'] == 'diagnostic':
            if key in DIAGNOSTIC_RUNS:
                selected.append(case)
            continue
        startup_rejected = any('error_m' not in row['baseline'] for row in observations)
        if (startup_rejected and rejected >= 2) or (not startup_rejected and accepted >= 1):
            continue
        _select_preset_goal(session, case['task'])
        try:
            original_goal(session.goal_rgb, session.goal_K)
        except ValueError:
            continue
        selected.append(case)
        rejected += int(startup_rejected)
        accepted += int(not startup_rejected)
    return selected


def run(study, output, previous=None):
    protocol, first, hashes, session, models = load_study_context(study, SpawnSession, DIAGNOSTIC[0][0])
    second, second_hashes = load_policy_configs(study, protocol, REPLICATION_SEED)
    configs = {TRAINING_SEED: first, REPLICATION_SEED: second}
    checkpoints = {TRAINING_SEED: hashes, REPLICATION_SEED: second_hashes}
    policies = {TRAINING_SEED: models, REPLICATION_SEED: {
        arm: _new_policy(cfg, cfg['local_policy']['checkpoint']) for arm, cfg in second.items()
    }}
    variants = REFINEMENT_VARIANTS if previous is not None else VARIANTS
    conditions = tuple((seed, arm, variant) for seed in configs for arm in POLICY_ARMS for variant in variants)
    output.mkdir(parents=True, exist_ok=True)
    database = session.navigator.database
    _attach_association_caches(database)
    config = first[POLICY_ARMS[0]]
    weight = config['gsnav']['localization']['depth_alignment_weight']
    original_goal, original_frame = verified_associations(database, weight)
    index_folder = previous if previous is not None else output
    geometry = StartupRGBD(database.atlas, index_folder / 'depth-index.npz')
    fallback = _memoize(geometry.localize, frame_key)
    rejected = saved_rejection_cache(previous) if previous is not None else {}
    old_rows = prior_navigation(previous) if previous is not None else {}

    def startup_recovery(frame, *, prior=None):
        if prior is not None:
            return original_frame(frame, prior=prior)
        if rejected:
            key = sha256(repr(frame_key(frame)).encode()).hexdigest()
            old_failure = rejected.get(key)
            if old_failure is not None:
                if old_failure[1] is not None:
                    raise ValueError(old_failure[1])
                return fallback(frame)
        try:
            return original_frame(frame)
        except ValueError:
            return fallback(frame)

    cases = rewrite_tasks(study, session, config, refine=previous is not None)
    matcher_sha = sha256(Path(startup_rgbd.__file__).read_bytes()).hexdigest()
    baseline_frame, recovery_frame, recovery_probe = original_frame, startup_recovery, fallback
    if previous is not None:
        import startup_rgbd_v2

        matcher = startup_rgbd_v2.StartupRGBDRefined(database.atlas, index_folder / 'depth-index.npz')
        recovery_probe = _memoize(matcher.localize, frame_key)
        matcher_sha = sha256(Path(startup_rgbd_v2.__file__).read_bytes()).hexdigest()
        baseline_frame = startup_recovery

        def recovery_frame(frame, *, prior=None):
            if prior is not None:
                return baseline_frame(frame, prior=prior)
            try:
                return baseline_frame(frame)
            except ValueError:
                return recovery_probe(frame)

        cases = pick_hard_views(cases, session, config, output / 'texture-screen.json')
    probes = verify_frames(cases, session, first, baseline_frame, recovery_probe, output / 'startup-probes.json')
    cases = choose_runs(probes, session, original_goal)
    case_specs = [{k: row[k] for k in ('task', 'placement', 'test_seed', 'case', 'split')} for row in cases]
    spec = dict(configs=configs, checkpoints=checkpoints, cases=case_specs, conditions=conditions,
                matcher_sha256=matcher_sha, maximum_sim_seconds=protocol['max_sim_seconds'],
                goal_radius_m=protocol['success_radius_m'])
    if previous is not None:
        spec['previous_inputs'] = {name: sha256((previous / name).read_bytes()).hexdigest()
                                   for name in ('startup-probes.json', 'navigation-trials.jsonl')}
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    expected = {(entry['task']['id'], *condition) for entry in cases for condition in conditions}
    trials = output / 'navigation-trials.jsonl'
    stored = read_rows(trials) if trials.exists() else []
    results = {result_key(row): row for row in stored}
    if (len(results) != len(stored) or not set(results) <= expected
            or any(row['protocol_sha256'] != digest for row in stored)):
        raise ValueError('Existing startup trial records differ from this experiment')

    for index, entry in enumerate(cases):
        task = dict(entry['task'], start=entry['placement']['start'])
        key = entry['test_seed'], entry['case']
        goal_match = original_goal
        if key in DOUBLE_GOAL:
            extra = second_image(session, task)

            def goal_match(rgb, intrinsics):
                return match_with_second_view(rgb, extra, intrinsics, original_goal, database.atlas,
                                              yaw_offset_rad=YAW_OFFSET_RAD)

            goal_match = _memoize(goal_match, _image_key)
        offset = index % len(conditions)
        for seed, arm, variant in conditions[offset:] + conditions[:offset]:
            trial_key = task['id'], seed, arm, variant
            if trial_key in results:
                continue
            events = []

            def record(event):
                events.append(dict(event, sim_time_s=session.step_index * session.control_period))

            frame_match = baseline_frame if variant == variants[0] else recovery_frame
            reference = old_rows.get(trial_key[:3]) if variant == variants[0] else None
            if reference is not None:
                if ((reference['start'], reference['goal']) != (task['start'], task['goal'])
                        or reference['checkpoint_sha256'] != checkpoints[seed][arm]
                        or reference['goal_radius_m'] != protocol['success_radius_m']
                        or reference['elapsed_s'] > protocol['max_sim_seconds']):
                    raise ValueError('Prior baseline trial differs from this refinement study')
                row = dict(reference, previous_protocol_sha256=reference['protocol_sha256'], reused=True)
                events = reference['intervention_events']
                arrivals = reference['arrival_events']
            else:
                with (
                    patch.object(database, 'localize_goal', goal_match),
                    patch.object(database, 'localize_frame', frame_match),
                    relock_with_guard(session, configs[seed][arm], record),
                ):
                    row = _evaluate_case(session, configs[seed][arm], policies[seed][arm], *key, task,
                                         protocol['max_sim_seconds'])
                if session.placement_contact or session.placement_fallen:
                    raise ValueError('Unexpected contact or fall at a verified startup placement')
                row['reused'] = False
                arrivals = session.arrival_events
            row.update(task_id=task['id'], test_seed=key[0], case=key[1], split=entry['split'], policy_arm=arm,
                       training_seed=seed, variant=variant, start=task['start'], goal=task['goal'],
                       goal_input='two_views' if key in DOUBLE_GOAL else 'one_view', intervention_events=events,
                       arrival_events=arrivals, checkpoint_sha256=checkpoints[seed][arm],
                       protocol_sha256=digest, **protocol['arms'][arm])
            results[trial_key] = row
            _save_progress(trials, results)
            brief = {k: v for k, v in row.items() if k not in ('arrival_events', 'intervention_events')}
            print(json.dumps(dict(brief, stage='startup_navigation'), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--refinement-from', type=Path, help='completed first depth-index study directory')
    args = parser.parse_args()
    run(args.study, args.output, args.refinement_from)


if __name__ == '__main__':
    main()
