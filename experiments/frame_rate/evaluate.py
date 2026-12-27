"""Evaluate trained sensor-rate variants on the same held-out Go2 tasks."""

from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.live_sim import Session
from go2_gs_image_nav.gsnav.model import TemporalPolicy
from go2_gs_image_nav.gsnav.scene import perturb_image


def _shared_config(config):
    common = deepcopy(config)
    del common['rates']['sensor_hz']
    del common['gsnav']['model']['context']
    del common['local_policy']['checkpoint']
    return common


def _image_key(*arrays):
    return tuple((array.shape, array.dtype.str, sha256(array.tobytes()).digest()) for array in arrays)


def _memoize(query, key_of):
    cache = {}

    def read(*args):
        key = key_of(*args)
        if key not in cache:
            try:
                cache[key] = query(*args), None
            except ValueError as error:
                cache[key] = None, str(error)
        estimate, error = cache[key]
        if error is not None:
            raise ValueError(error)
        return estimate

    return read


def _attach_association_caches(database):
    """Reuse startup matches only when all inputs to the matcher are identical."""
    database.localize_goal = _memoize(getattr(database, 'localize_goal', database.localize), _image_key)
    localize_frame = database.localize_frame
    initial_match = _memoize(localize_frame, lambda frame: _image_key(frame.rgb, frame.depth_m, frame.valid, frame.K))

    def localize_live_frame(frame, *, prior=None):
        if prior is None:
            return initial_match(frame)
        return localize_frame(frame, prior=prior)

    database.localize_frame = localize_live_frame


def _route_cells(navigation_map, task):
    endpoints = []
    for name in ('start', 'goal'):
        xy = navigation_map.nearest(task[name][:2])
        endpoints.append(tuple(int(value) for value in navigation_map.cells(xy)))
    return tuple(sorted(endpoints))


def _held_out_cases(scene, seeds, cases_per_seed, excluded_task_ids, excluded_tasks):
    seen_ids = set(excluded_task_ids)
    seen_cells = {_route_cells(scene.map, task) for task in excluded_tasks}
    cases = []
    for seed in seeds:
        for case, task in enumerate(scene.tasks(seed, cases_per_seed)):
            cells = _route_cells(scene.map, task)
            if task['id'] in seen_ids or cells in seen_cells:
                raise ValueError(f'held-out route overlaps another split or test route: {seed}/{case}')
            seen_ids.add(task['id'])
            seen_cells.add(cells)
            cases.append((seed, case, task))
    return cases


def _new_policy(config, checkpoint):
    local = config['local_policy']
    policy = TemporalPolicy(checkpoint, robot=config['robot'], camera=config['camera'],
                            device=local['device'], inference=config['gsnav']['inference'])
    _verify_context(config, policy)
    return policy


def _verify_context(config, policy):
    context = config['gsnav']['model']['context']
    if policy.history.maxlen != context:
        raise ValueError(f'{policy.path}: checkpoint context does not match configured {context} frames')


def _select_preset_goal(session, task):
    height = session.config['camera']['body_height_m']
    camera = pose(*task['goal'], z=height) @ session.scene.mount
    view = session.scene.renderer.render(camera, session.scene.K, *session.scene.size)
    session.select_goal(perturb_image(view.rgb), session.scene.K, camera[:2, 3])


def _distance(a, b):
    return float(np.linalg.norm(np.asarray(a) - b))


def _evaluate_case(session, config, policy, test_seed, case, task, max_sim_seconds):
    control_hz = config['rates']['control_hz']
    sensor_hz = config['rates']['sensor_hz']
    session.sensor_interval = round(control_hz / sensor_hz)
    session.navigator.policy = policy
    session.seed = test_seed + case
    session.sensors.seed = session.seed
    policy.seed = config['gsnav']['inference']['seed'] + session.seed
    policy.reset()
    policy.calls = 0
    session.plant.start = np.asarray(task['start'], dtype=float)
    session.epoch = 0
    session.reset()
    _select_preset_goal(session, task)

    failure_stage = None
    try:
        session.begin()
    except ValueError as error:
        failure_stage = 'goal_association' if session.navigator.goal is None else 'initial_association'
        session.finish('failed', str(error))

    goal = session.navigator.goal
    goal_error = None if goal is None else _distance(goal.image_position_xy, session.goal_marker)
    initial_position = session.navigator.tracker.x
    initial_error = None
    if initial_position is not None:
        initial_error = _distance(initial_position[:2], session.plant.xyyaw[:2])

    step_limit = math.floor(max_sim_seconds * control_hz + 1e-9)
    ticks = 0
    tick_wall_s = 0.0
    max_control_step_s = None
    if session.status in ('running', 'braking'):
        started = perf_counter()
        while session.status in ('running', 'braking') and session.step_index < step_limit:
            tick_started = perf_counter()
            try:
                session.tick()
            except ValueError as error:
                session.finish('failed', str(error))
            tick_duration = perf_counter() - tick_started
            ticks += 1
            max_control_step_s = max(max_control_step_s or 0.0, tick_duration)
        tick_wall_s = perf_counter() - started
        if session.status in ('running', 'braking'):
            session.finish('failed', 'simulation_time_limit')
        if session.status == 'failed':
            failure_stage = 'navigation'

    estimated, _ = session.goal_distances
    actual = _distance(session.plant.xyyaw[:2], session.goal_marker)
    status, reason = session.status, session.reason
    stopping_radius = session.navigator.stopping_radius
    if status == 'reached' and actual > stopping_radius:
        status, reason = 'failed', 'estimated_arrival_outside_goal'
        failure_stage = 'arrival_verification'
    return dict(status=status, reason=reason, failure_stage=failure_stage,
                controller_status=session.status, elapsed_s=session.step_index * session.control_period,
                estimated_remaining_m=estimated, actual_remaining_m=actual,
                goal_localization_error_m=goal_error, initial_localization_error_m=initial_error,
                goal_radius_m=stopping_radius, visual=session.visual_counts,
                contact=bool(session.plant.contact), fallen=bool(session.plant.fallen),
                policy_calls=policy.calls, control_steps=session.step_index, tick_calls=ticks,
                tick_wall_s=tick_wall_s, max_control_step_s=max_control_step_s)


def _row_key(row):
    return row['arm'], row['training_seed'], row['test_seed'], row['case'], row['task_id']


def _read_completed(path, expected, protocol_digest):
    records = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = _row_key(row)
            if key not in expected or key in records or row['protocol_sha256'] != protocol_digest:
                raise ValueError(f'incompatible or duplicate evaluation result at {path}: {key}')
            records[key] = row
    return records


def _save_progress(path, records):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as file:
        for row in records.values():
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=file)
    temporary.replace(path)


def evaluate_experiment(config_paths, checkpoints, output_path, test_seeds, cases_per_seed,
                        max_sim_seconds, excluded_task_ids, excluded_tasks=()):
    """Run all arm/seed/task combinations and save one independent result per run."""
    arms = tuple(config_paths)
    test_seeds = tuple(test_seeds)
    output_path = Path(output_path)
    if len(arms) != 2 or set(arms) != set(checkpoints):
        raise ValueError('provide configurations and checkpoints for both evaluation arms')
    base_arm, other_arm = arms
    training_seeds = tuple(sorted(checkpoints[base_arm]))
    if not training_seeds or set(training_seeds) != set(checkpoints[other_arm]):
        raise ValueError('provide two arms with the same nonempty set of training seeds')
    if not test_seeds or cases_per_seed < 1 or not math.isfinite(max_sim_seconds) or max_sim_seconds <= 0:
        raise ValueError('evaluation requires test routes and a finite positive simulation time limit')

    configs = {arm: load_config(path) for arm, path in config_paths.items()}
    if _shared_config(configs[base_arm]) != _shared_config(configs[other_arm]):
        raise ValueError('evaluation configs may differ only in sensor rate, context and checkpoint')
    first_seed = training_seeds[0]
    digests = {arm: {seed: sha256(Path(path).read_bytes()).hexdigest()
                     for seed, path in checkpoints[arm].items()} for arm in arms}
    initial = deepcopy(configs[base_arm])
    initial['local_policy']['checkpoint'] = str(checkpoints[base_arm][first_seed])
    cv2.setNumThreads(1)
    session = Session(initial, 0, seed=test_seeds[0])
    initial_policy = session.navigator.policy
    _verify_context(initial, initial_policy)
    _attach_association_caches(session.navigator.database)

    cases = _held_out_cases(session.scene, test_seeds, cases_per_seed, excluded_task_ids, excluded_tasks)
    protocol = dict(arms=arms, configs=configs, checkpoints=digests, cases=cases,
                    max_sim_seconds=max_sim_seconds, map_sha256=session.scene.manifest['source_sha256'])
    digest = sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    expected = {(arm, seed, test_seed, case, task['id'])
                for arm in arms for seed in training_seeds for test_seed, case, task in cases}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = _read_completed(output_path, expected, digest)

    for seed_index, training_seed in enumerate(training_seeds):
        policies = {}
        if training_seed == first_seed:
            policies[base_arm] = initial_policy
        for route_index, (test_seed, case, task) in enumerate(cases):
            order = arms if (seed_index + route_index) % 2 == 0 else arms[::-1]
            for arm in order:
                key = arm, training_seed, test_seed, case, task['id']
                if key in records:
                    continue
                config = configs[arm]
                if arm not in policies:
                    policies[arm] = _new_policy(config, checkpoints[arm][training_seed])
                row = dict(arm=arm, training_seed=training_seed, test_seed=test_seed, case=case,
                           task_id=task['id'], geodesic_m=task['geodesic_m'], start=task['start'],
                           goal=task['goal'], protocol_sha256=digest,
                           checkpoint_sha256=digests[arm][training_seed])
                row.update(_evaluate_case(session, config, policies[arm], test_seed, case, task,
                                          max_sim_seconds))
                records[key] = row
                _save_progress(output_path, records)
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    return list(records.values())
