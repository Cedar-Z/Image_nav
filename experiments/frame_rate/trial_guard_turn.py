"""Compare action guard variants on matched 5 Hz and 10 Hz simulation routes."""

import argparse
from contextlib import contextmanager, nullcontext
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from go2_gs_image_nav.gsnav import safety

import action_guard
import spawn_clearance
import visual_relock
from evaluate import _attach_association_caches, _evaluate_case, _held_out_cases, _memoize, _new_policy, _save_progress
from startup_rgbd_v2 import StartupRGBDRefined
from trial_action_feasibility import DEBUG_CASE, paired_associations, replay_controls
from trial_arrival import POLICY_ARMS, TRAINING_SEED
from trial_guard_recovery import REPLICATION_SEED
from trial_localization import verified_associations
from trial_rgbd_tracking import load_policy_configs, load_study_context
from trial_spawn_clearance import SpawnSession, read_rows, result_key, route_cohort
from trial_startup_rgbd import frame_key


FRESH_SEEDS = (255101, 265101)
CASES_PER_SEED = 2
OLDER_SEEDS = (185101, 195101, 205101, 215101, 225101, 235101, 245101)
VARIANTS = ('original_guard', 'guard_turn_first')
VIABILITY_RECHECK = {(255101, 0), (265101, 1)}
CONFIRMATION_SEED = 73
CONFIRMATION_CASE = (265101, 1)
TERMINAL_RECHECK = (255101, 0)


def independent_cases(study, session, config):
    _, spawn_routes, excluded = route_cohort(study, session.scene)
    excluded += [task for _, _, task in spawn_routes]
    excluded += [task for seed in OLDER_SEEDS for task in session.scene.tasks(seed, 4)]
    fresh = _held_out_cases(session.scene, FRESH_SEEDS, CASES_PER_SEED,
                            {task['id'] for task in excluded}, excluded)
    geometry = spawn_clearance.SpawnClearance(session.scene.map, config)
    audited = []
    for seed, case, task in fresh:
        placement = geometry.check(task['start'])
        audited.append(dict(test_seed=seed, case=case, task=task, placement=placement,
                            eligible=not (placement['contact'] or placement['fallen'])))
    return audited


def run(study, depth_index, previous, output, split, intervention='turn', replay_fresh=None, *, confirm_progress=False,
        replay_measured=None, scale_calibration=None):
    guards = {'original_guard': action_guard.action_guard}
    if intervention == 'margin':
        import margin_first_guard

        guards['padded_short_first'] = margin_first_guard.margin_first_guard
        intervention_sources = (margin_first_guard,)
    elif intervention == 'viability':
        import successor_guard

        guards['successor'] = successor_guard.successor_guard
        guards['robust_successor'] = partial(successor_guard.successor_guard, robust=True)
        intervention_sources = (safety, successor_guard)
    elif intervention == 'progress':
        import progress_successor_guard
        import successor_guard

        guards['progress_successor'] = progress_successor_guard.progress_successor_guard
        intervention_sources = (safety, successor_guard, progress_successor_guard)
    elif intervention == 'odometry-brake':
        import measured_twist_guard

        guards['measured_twist'] = measured_twist_guard.measured_twist_guard
        intervention_sources = (safety, measured_twist_guard)
    elif intervention == 'arrival-audit':
        import arrival_audit
        import measured_twist_guard

        @contextmanager
        def audited_guard(session, config, record):
            with measured_twist_guard.measured_twist_guard(session, config, record), arrival_audit.audit_arrival(session, record):
                yield

        guards = {'observed_measured_twist': audited_guard}
        intervention_sources = (safety, arrival_audit, measured_twist_guard)
    elif intervention in ('terminal-recovery', 'odometry-scale', 'rgbd-motion-shadow', 'motion-comparison'):
        import arrival_audit
        import measured_twist_guard

        @contextmanager
        def terminal_guard(session, config, record, *, augment=None):
            with (
                measured_twist_guard.measured_twist_guard(session, config, record),
                arrival_audit.audit_arrival(session, record) as record_observation,
            ):
                with nullcontext() if augment is None else augment(session, config, record_observation):
                    yield

        guards = {'measured_twist': terminal_guard}
        intervention_sources = (safety, arrival_audit, measured_twist_guard)
        if intervention == 'terminal-recovery':
            import goal_relative_rgbd
            import verified_terminal_rgbd

            shadow = partial(verified_terminal_rgbd.verified_terminal_rgbd, shadow=True)
            guards['verified_terminal_shadow'] = partial(terminal_guard, augment=shadow)
            guards['goal_relative'] = partial(terminal_guard, augment=goal_relative_rgbd.goal_relative_rgbd)
            intervention_sources += (goal_relative_rgbd, verified_terminal_rgbd)
        elif intervention == 'odometry-scale':
            import odometry_scale

            intervention_sources += (odometry_scale,)
        else:
            import rgbd_odometry
            import rgbd_pair_motion

            shadow = intervention == 'rgbd-motion-shadow'
            local_motion = partial(rgbd_odometry.rgbd_odometry, shadow=shadow)
            guards['rgbd_forward_shadow' if shadow else 'rgbd_forward'] = partial(terminal_guard, augment=local_motion)
            intervention_sources += (rgbd_odometry, rgbd_pair_motion)
            if not shadow:
                import stale_odometry_scale

                measured_scale = json.loads(scale_calibration.read_text(encoding='utf-8'))['forward_scale']
                adapt_scale = partial(stale_odometry_scale.stale_odometry_scale, forward_scale=measured_scale)
                guards['stale_forward_scale'] = partial(terminal_guard, augment=adapt_scale)
                intervention_sources += (stale_odometry_scale,)
    elif intervention == 'brake-preview':
        import brake_trace

        @contextmanager
        def traced_guard(session, config, record):
            with action_guard.action_guard(session, config, record), brake_trace.trace_brake(session, config, record):
                yield

        guards = {'observed_original': traced_guard}
        intervention_sources = (safety, brake_trace)
    else:
        guards[VARIANTS[1]] = turn_guard
        intervention_sources = ()
    protocol, primary, hashes, session, models = load_study_context(study, SpawnSession, DEBUG_CASE[0])
    if confirm_progress:
        configs, checkpoints, policies = {}, {}, {}
        training_seed = CONFIRMATION_SEED
    else:
        configs = {TRAINING_SEED: primary}
        checkpoints = {TRAINING_SEED: hashes}
        policies = {TRAINING_SEED: models}
        training_seed = REPLICATION_SEED
    configs[training_seed], checkpoints[training_seed] = load_policy_configs(study, protocol, training_seed)
    policies[training_seed] = {arm: _new_policy(config, config['local_policy']['checkpoint'])
                               for arm, config in configs[training_seed].items()}
    first = POLICY_ARMS[0]
    database = session.navigator.database
    _attach_association_caches(database)
    original_goal, live_frame = verified_associations(database, primary[first]['gsnav']['localization']['depth_alignment_weight'])
    refined = None
    controls, measured_controls, probes, paired_startup = {}, {}, {}, False
    output.mkdir(parents=True, exist_ok=True)
    calibration = None
    if intervention == 'odometry-scale':
        calibration = odometry_scale.fit_forward_scale(primary[first])
        adjust_scale = partial(odometry_scale.calibrated_odometry, forward_scale=calibration['forward_scale'])
        guards['calibrated_odometry'] = partial(terminal_guard, augment=adjust_scale)
        (output / f'{split}-forward-scale-calibration.json').write_text(
            json.dumps(calibration, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps(dict(stage='forward_odometry_calibration', **calibration), allow_nan=False), flush=True)
    if split == 'diagnostic':
        paired_startup = True
        reference = previous / 'stricter-gate-trials.jsonl'
        controls = {result_key(row)[:3]: row for row in replay_controls(reference)}
        if len(controls) != len(POLICY_ARMS) * len(policies):
            raise ValueError('Missing known paired controls')
        probes = {(row['task']['id'], row['policy_arm']): row
                  for row in json.loads((previous / 'startup-probes.json').read_text(encoding='utf-8'))}
        refined = _memoize(StartupRGBDRefined(database.atlas, depth_index).localize, frame_key)
        control = next(iter(controls.values()))
        task = dict(probes[control['task_id'], first]['task'], start=control['start'])
        routes = [(*DEBUG_CASE, task)]
        route_sources = dict(previous_sha256=sha256(reference.read_bytes()).hexdigest())
    else:
        audit = independent_cases(study, session, primary[first])
        if intervention in ('viability', 'progress', 'odometry-brake'):
            selected_routes = {CONFIRMATION_CASE} if confirm_progress else VIABILITY_RECHECK
            audit = [row for row in audit if (row['test_seed'], row['case']) in selected_routes]
        elif intervention in ('terminal-recovery', 'odometry-scale', 'rgbd-motion-shadow', 'motion-comparison'):
            audit = [row for row in audit if (row['test_seed'], row['case']) == TERMINAL_RECHECK]
        placement_name = 'confirmation-placement-audit.json' if confirm_progress else 'fresh-placement-audit.json'
        (output / placement_name).write_text(json.dumps(audit, indent=2, allow_nan=False), encoding='utf-8')
        routes = [(row['test_seed'], row['case'], row['task']) for row in audit if row['eligible']]
        if confirm_progress and len(routes) != 1:
            raise ValueError('Expected one clear confirmation route')
        route_sources = dict(placement_audit=audit)
        print(json.dumps(dict(stage='fresh_placements', eligible=len(routes), screened=len(audit))), flush=True)
        if replay_fresh is not None:
            route_ids = {task['id'] for _, _, task in routes}
            controls = {result_key(row)[:3]: row for row in read_rows(replay_fresh)
                        if row['variant'] == 'original_guard' and row['task_id'] in route_ids}
            if len(controls) != len(routes) * len(POLICY_ARMS) * len(policies):
                raise ValueError('Missing route recheck controls')
            route_sources['previous_sha256'] = sha256(replay_fresh.read_bytes()).hexdigest()

    if replay_measured is not None:
        measured_keys = {(task['id'], seed, arm) for _, _, task in routes for seed, arm in product(policies, POLICY_ARMS)}
        measured_controls = {result_key(row)[:3]: row for row in read_rows(replay_measured)
                             if row['variant'] in ('observed_measured_twist', 'measured_twist')
                             and result_key(row)[:3] in measured_keys}
        if measured_controls.keys() != measured_keys:
            raise ValueError('Missing measured-twist navigation controls')
        route_sources['measured_controls_sha256'] = sha256(replay_measured.read_bytes()).hexdigest()

    grid = tuple(product(policies, POLICY_ARMS, guards))
    sources = {module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
               for module in (action_guard, visual_relock, *intervention_sources)}
    spec = dict(split=split, routes=routes, grid=grid, configs=configs, checkpoints=checkpoints, sources=sources,
                goal_radius_m=protocol['success_radius_m'], max_sim_seconds=protocol['max_sim_seconds'], **route_sources)
    if calibration is not None:
        spec['odometry_calibration'] = calibration
    if scale_calibration is not None:
        spec['scale_source_sha256'] = sha256(scale_calibration.read_bytes()).hexdigest()
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    label = 'confirmation' if confirm_progress else split
    destination = output / f'{label}-{intervention}-trials.jsonl'
    rows = read_rows(destination) if destination.exists() else []
    results = {result_key(row): row for row in rows}
    expected = {(task['id'], *condition) for _, _, task in routes for condition in grid}
    if (len(results) != len(rows) or not set(results) <= expected
            or any(row['protocol_sha256'] != digest for row in rows)):
        raise ValueError('Existing results differ from the paired comparison')

    for index, (test_seed, case, task) in enumerate(routes):
        offset = index % len(grid)
        associations = {}
        for training_seed, arm, variant in grid[offset:] + grid[:offset]:
            key = task['id'], training_seed, arm, variant
            if key in results:
                continue
            config, policy = configs[training_seed][arm], policies[training_seed][arm]
            checkpoint = checkpoints[training_seed][arm]
            control = controls.get(key[:3])
            reference = measured_controls.get(key[:3]) if variant == 'measured_twist' else None
            if control is not None and variant == 'original_guard':
                reference = control
            reuse = reference is not None
            for existing in (control, reference):
                if existing is not None and (existing['checkpoint_sha256'], existing['start'], existing['goal'],
                                             existing['goal_radius_m']) != (
                        checkpoint, task['start'], task['goal'], protocol['success_radius_m']):
                    raise ValueError('Control used a different task, checkpoint, or goal radius')
            if reuse:
                row = dict(reference, previous_protocol_sha256=reference['protocol_sha256'])
            else:
                goal, frame = original_goal, live_frame
                if paired_startup:
                    if arm not in associations:
                        _, goal, frame = paired_associations(session, control, probes[task['id'], arm],
                                                              original_goal, live_frame, refined)
                        associations[arm] = goal, frame
                    goal, frame = associations[arm]
                events = []

                def record(event):
                    events.append(dict(event, sim_time_s=session.step_index * session.control_period))

                with (
                    patch.object(database, 'localize_goal', goal), patch.object(database, 'localize_frame', frame),
                    visual_relock.visual_relock(session, config, record),
                    guards[variant](session, config, record),
                ):
                    limit = 4.3 if variant == 'observed_original' else protocol['max_sim_seconds']
                    row = _evaluate_case(session, config, policy, test_seed, case, task, limit)
                if session.placement_contact or session.placement_fallen:
                    raise ValueError(f'Placement audit differs from navigation for {key}')
                row.update(intervention_events=events, arrival_events=session.arrival_events)
            row.update(task_id=task['id'], test_seed=test_seed, case=case, training_seed=training_seed,
                       policy_arm=arm, variant=variant, start=task['start'], goal=task['goal'], split=label,
                       reused=reuse, checkpoint_sha256=checkpoint, protocol_sha256=digest, **protocol['arms'][arm])
            results[key] = row
            _save_progress(destination, results)
            guard = next((event for event in row['intervention_events'] if event['event'] == 'action_guard'), {})
            report = {name: row[name] for name in ('test_seed', 'case', 'training_seed', 'policy_arm', 'variant',
                                                  'status', 'reason', 'elapsed_s', 'actual_remaining_m', 'contact', 'fallen')}
            print(json.dumps(dict(report, guard_stops=guard.get('stops'), heading_turns=guard.get('route_turn_issued'),
                                  shorter_holds=guard.get('short_issued'),
                                  successor_checks=guard.get('successor_checks'),
                                  successor_vetoes=guard.get('successor_vetoes'),
                                  successor_alternatives=guard.get('successor_alternatives'),
                                  no_successor_stops=guard.get('no_successor_stops'),
                                  reused=reuse), allow_nan=False), flush=True)
    if results.keys() != expected:
        raise ValueError('Incomplete paired comparison')


def turn_guard(session, config, record):
    return action_guard.action_guard(session, config, record, turn_before_drive=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'depth-index', 'previous', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--split', choices=('diagnostic', 'fresh'), required=True)
    parser.add_argument('--intervention', choices=('turn', 'margin', 'viability', 'progress', 'odometry-brake',
                                                   'brake-preview', 'arrival-audit', 'terminal-recovery', 'odometry-scale',
                                                   'rgbd-motion-shadow', 'motion-comparison'),
                        default='turn')
    parser.add_argument('--replay-fresh', type=Path)
    parser.add_argument('--replay-measured', type=Path)
    parser.add_argument('--scale-calibration', type=Path)
    parser.add_argument('--confirm-progress', action='store_true')
    args = parser.parse_args()
    if args.replay_fresh is not None and args.split != 'fresh':
        parser.error('--replay-fresh requires --split fresh')
    if args.intervention in ('brake-preview', 'arrival-audit') and args.split != 'diagnostic':
        parser.error(f'--intervention {args.intervention} requires --split diagnostic')
    if args.confirm_progress and (args.intervention != 'progress' or args.split != 'fresh' or args.replay_fresh):
        parser.error('--confirm-progress requires fresh progress trials without replayed controls')
    if args.replay_measured is not None and args.intervention not in ('terminal-recovery', 'odometry-scale',
                                                                    'rgbd-motion-shadow', 'motion-comparison'):
        parser.error('--replay-measured requires measured-twist controls for the selected trial')
    if bool(args.scale_calibration) != (args.intervention == 'motion-comparison'):
        parser.error('--intervention motion-comparison and --scale-calibration must be used together')
    run(args.study, args.depth_index, args.previous, args.output, args.split, args.intervention, args.replay_fresh,
        confirm_progress=args.confirm_progress, replay_measured=args.replay_measured,
        scale_calibration=args.scale_calibration)


if __name__ == '__main__':
    main()
