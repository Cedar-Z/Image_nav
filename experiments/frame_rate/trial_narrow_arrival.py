"""Run paired narrow-clearance and premature-stop diagnostics at both sensor rates."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from go2_gs_image_nav.gsnav import safety

import action_guard
import arrival_audit
from evaluate import _attach_association_caches, _evaluate_case, _memoize, _new_policy, _save_progress
import measured_twist_guard
import odometry_scale
from startup_rgbd_v2 import StartupRGBDRefined
import stale_odometry_scale
from trial_action_feasibility import DEBUG_CASE, paired_associations, replay_controls
from trial_arrival import POLICY_ARMS, TRAINING_SEED
from trial_guard_recovery import REPLICATION_SEED
from trial_localization import verified_associations
from trial_rgbd_tracking import load_policy_configs, load_study_context
from trial_spawn_clearance import SpawnSession, read_rows, result_key
from spawn_clearance import SpawnClearance
from trial_startup_rgbd import frame_key
import visual_relock


STOP_CASES = ((255101, 0), (65101, 2))


def run(study, startup_previous, depth_index, comparison, recovery, output, suite):
    if suite == 'narrow':
        import uncertainty_guard as intervention

        variants = dict(stale_forward_scale=(False, False), stale_uncertainty_guard=(False, True),
                        calibrated_odometry=(True, False), calibrated_uncertainty_guard=(True, True))
    elif suite == 'stop':
        import guarded_arrival as intervention

        variants = dict(stale_forward_scale=(False, False), clearance_guarded_arrival=(False, True))
    elif suite == 'confirm':
        import certified_arrival as intervention
        import guarded_arrival

        variants = dict(clearance_guarded_arrival=(False, False), certified_arrival=(False, True))
    else:
        import guarded_arrival
        import uncertainty_guard as intervention

        variants = dict(stale_forward_scale=(False, False), combined_narrow_arrival=(False, True))

    protocol, primary, hashes, session, models = load_study_context(study, SpawnSession, DEBUG_CASE[0])
    secondary, other_hashes = load_policy_configs(study, protocol, REPLICATION_SEED)
    configs = {TRAINING_SEED: primary, REPLICATION_SEED: secondary}
    checkpoints = {TRAINING_SEED: hashes, REPLICATION_SEED: other_hashes}
    policies = {TRAINING_SEED: models, REPLICATION_SEED: {
        arm: _new_policy(config, config['local_policy']['checkpoint']) for arm, config in secondary.items()
    }}
    calibration_file = recovery / 'fresh-forward-scale-calibration.json'
    scale = json.loads(calibration_file.read_text(encoding='utf-8'))['forward_scale']
    startup_file = startup_previous / 'stricter-gate-trials.jsonl'
    probes_file = startup_previous / 'startup-probes.json'
    controls_paths = {
        'narrow': (comparison / 'diagnostic-motion-comparison-trials.jsonl', recovery / 'diagnostic-odometry-scale-trials.jsonl'),
        'stop': (comparison / 'fresh-motion-comparison-trials.jsonl',),
        'confirm': (output / 'stop-trials.jsonl',),
        'combined': (output / 'stop-trials.jsonl',),
    }[suite]
    controls = {result_key(row): row for path in controls_paths for row in read_rows(path)
                if row['variant'] in variants and not variants[row['variant']][1]}
    previous_paths = controls_paths + ((startup_file, probes_file) if suite == 'narrow' else ())

    db = session.navigator.database
    _attach_association_caches(db)
    first = primary[POLICY_ARMS[0]]
    original_goal, live_frame = verified_associations(db, first['gsnav']['localization']['depth_alignment_weight'])
    associations = {}
    if suite == 'narrow':
        original = {result_key(row)[:3]: row for row in replay_controls(startup_file)}
        probes = {(row['task']['id'], row['policy_arm']): row
                  for row in json.loads(probes_file.read_text(encoding='utf-8'))}
        refined = _memoize(StartupRGBDRefined(db.atlas, depth_index).localize, frame_key)
        exemplar = next(iter(original.values()))
        routes = [(*DEBUG_CASE, dict(probes[exemplar['task_id'], POLICY_ARMS[0]]['task'], start=exemplar['start']))]
        for arm in POLICY_ARMS:
            task_id = exemplar['task_id']
            startup = original[task_id, TRAINING_SEED, arm]
            _, goal, frame = paired_associations(session, startup, probes[task_id, arm], original_goal, live_frame, refined)
            associations[arm] = goal, frame
    else:
        geometry = SpawnClearance(session.scene.map, first)
        routes = []
        for seed, case in (STOP_CASES[:1] if suite == 'combined' else STOP_CASES):
            task = session.scene.tasks(seed, case + 1)[case]
            placement = geometry.check(task['start'])
            if placement['contact'] or placement['fallen']:
                raise ValueError(f'Unexpected starting contact on {seed}/{case}')
            routes.append((seed, case, task))

    conditions = tuple(product(policies, POLICY_ARMS, variants))
    modules = (intervention, safety, visual_relock, arrival_audit, action_guard, measured_twist_guard,
               stale_odometry_scale, odometry_scale)
    if suite in ('confirm', 'combined'):
        modules += (guarded_arrival,)
    source_digests = {module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest() for module in modules}
    source_digests['runner'] = sha256(Path(__file__).read_bytes()).hexdigest()
    spec = dict(suite=suite, routes=routes, conditions=conditions, configs=configs, checkpoints=checkpoints,
                calibration=scale, maximum_seconds=protocol['max_sim_seconds'], radius_m=protocol['success_radius_m'],
                sources=source_digests,
                earlier={path.name: sha256(path.read_bytes()).hexdigest() for path in (*previous_paths, calibration_file)})
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f'{suite}-trials.jsonl'
    saved = read_rows(destination) if destination.exists() else []
    results = {result_key(row): row for row in saved}
    expected = {(task['id'], *condition) for _, _, task in routes for condition in conditions}
    if len(results) != len(saved) or not results.keys() <= expected or any(row['protocol_sha256'] != digest for row in saved):
        raise ValueError('Existing results differ from this paired comparison')

    for index, (test_seed, case, task) in enumerate(routes):
        shift = index % len(conditions)
        for seed, arm, variant in conditions[shift:] + conditions[:shift]:
            key = task['id'], seed, arm, variant
            if key in results:
                continue
            config, policy = configs[seed][arm], policies[seed][arm]
            always, changed = variants[variant]
            row = controls.get(key)
            reused = row is not None
            if reused:
                if (row['checkpoint_sha256'], row['start'], row['goal'], row['goal_radius_m']) != (
                        checkpoints[seed][arm], task['start'], task['goal'], protocol['success_radius_m']):
                    raise ValueError(f'Prior baseline does not match {key}')
                row = dict(row, previous_protocol_sha256=row['protocol_sha256'])
            else:
                events = []

                def record(event):
                    events.append(dict(event, sim_time_s=session.step_index * session.control_period))

                goal, frame = associations.get(arm, (original_goal, live_frame))
                scale_guard = odometry_scale.calibrated_odometry if always else stale_odometry_scale.stale_odometry_scale
                motion_guard = (intervention.uncertainty_guard if suite in ('narrow', 'combined') and changed
                                else measured_twist_guard.measured_twist_guard)
                with ExitStack() as stack:
                    stack.enter_context(patch.object(db, 'localize_goal', goal))
                    stack.enter_context(patch.object(db, 'localize_frame', frame))
                    stack.enter_context(visual_relock.visual_relock(session, config, record))
                    stack.enter_context(motion_guard(session, config, record))
                    observe = stack.enter_context(arrival_audit.audit_arrival(session, record))
                    stack.enter_context(scale_guard(session, config, observe, forward_scale=scale))
                    if suite == 'stop' and changed:
                        stack.enter_context(intervention.guarded_arrival(session, config, observe))
                    elif suite == 'confirm' and changed:
                        stack.enter_context(guarded_arrival.guarded_arrival(session, config, observe))
                        stack.enter_context(intervention.certified_arrival(session, config, observe))
                    elif suite == 'combined' and changed:
                        stack.enter_context(guarded_arrival.guarded_arrival(session, config, observe))
                    row = _evaluate_case(session, config, policy, test_seed, case, task, protocol['max_sim_seconds'])
                if session.placement_contact or session.placement_fallen:
                    raise ValueError(f'Start did not match the placement audit for {key}')
                row.update(intervention_events=events, arrival_events=session.arrival_events)

            row.update(task_id=task['id'], start=task['start'], goal=task['goal'], test_seed=test_seed, case=case,
                       training_seed=seed, policy_arm=arm, checkpoint_sha256=checkpoints[seed][arm], variant=variant,
                       replayed=reused, protocol_sha256=digest)
            results[key] = row
            _save_progress(destination, results)
            fields = ('test_seed', 'case', 'training_seed', 'policy_arm', 'variant', 'status', 'reason',
                      'elapsed_s', 'actual_remaining_m', 'estimated_remaining_m', 'contact', 'fallen')
            print(json.dumps({field: row[field] for field in fields}, allow_nan=False), flush=True)
    if results.keys() != expected:
        raise ValueError('Incomplete paired comparison')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('study', 'startup-previous', 'depth-index', 'comparison', 'recovery', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--suite', choices=('narrow', 'stop', 'confirm', 'combined'), required=True)
    args = parser.parse_args()
    run(args.study, args.startup_previous, args.depth_index, args.comparison, args.recovery, args.output, args.suite)


if __name__ == '__main__':
    main()
