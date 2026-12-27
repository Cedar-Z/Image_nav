"""Test an optional, known-angle second photo for goals rejected from one view."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from unittest.mock import patch

from evaluate import _attach_association_caches, _evaluate_case, _image_key, _memoize, _new_policy, _save_progress, _select_preset_goal
from go2_gs_image_nav.geometry import pose
from go2_gs_image_nav.gsnav.scene import perturb_image
from trial_arrival import POLICY_ARMS, TRAINING_SEED
from trial_goal_recovery import measure
from trial_guard_recovery import REPLICATION_SEED, relock_with_guard
from trial_localization import verified_associations
from trial_rgbd_tracking import load_policy_configs, load_study_context
from trial_spawn_clearance import SpawnSession, read_rows, result_key

from goal_second_view import match_with_second_view
import goal_second_view


YAW_OFFSET_RAD = math.pi / 2
VARIANTS = ('original_goal_match', 'second_goal_view')


def second_image(session, task):
    scene = session.scene
    camera = pose(*task['goal'], z=scene.config['camera']['body_height_m']) @ scene.mount
    rotate = pose(0., 0., YAW_OFFSET_RAD, z=0.)
    camera[:3, :3] = rotate[:3, :3] @ camera[:3, :3]
    rendered = scene.renderer.render(camera, scene.K, *scene.size)
    return perturb_image(rendered.rgb)


def run(study, output):
    probes_path = output / 'goal-probes.json'
    prior_path = output / 'navigation-trials.jsonl'
    probes = json.loads(probes_path.read_text(encoding='utf-8'))
    rejected = [row for row in probes if not row['baseline']['accepted']]
    rejected_ids = {row['task']['id'] for row in rejected}
    prior = [row for row in read_rows(prior_path) if row['variant'] == 'original_goal_match'
             and row['task_id'] in rejected_ids]
    if not prior or any(row['failure_stage'] != 'goal_association' for row in prior):
        raise ValueError('Expected single-view goal rejection controls')
    protocol, first, hashes, session, models = load_study_context(study, SpawnSession, rejected[0]['test_seed'])
    second, second_hashes = load_policy_configs(study, protocol, REPLICATION_SEED)
    configs = {TRAINING_SEED: first, REPLICATION_SEED: second}
    checkpoints = {TRAINING_SEED: hashes, REPLICATION_SEED: second_hashes}
    policies = {TRAINING_SEED: models, REPLICATION_SEED: {
        arm: _new_policy(config, config['local_policy']['checkpoint']) for arm, config in second.items()
    }}
    database = session.navigator.database
    _attach_association_caches(database)
    weight = first[POLICY_ARMS[0]]['gsnav']['localization']['depth_alignment_weight']
    baseline, live = verified_associations(database, weight)
    pairs = {}
    evaluations = []

    def find(rgb, intrinsics):
        extra = pairs.get(_image_key(rgb, intrinsics))
        if extra is None:
            raise ValueError('No second photograph matches the current goal input')
        value = match_with_second_view(rgb, extra, intrinsics, baseline, database.atlas, yaw_offset_rad=YAW_OFFSET_RAD)
        session.navigator.map.nearest(value.T_navigation_camera[:2, 3], tolerance=.5)
        return value

    localize_pair = _memoize(find, _image_key)
    for row in rejected:
        task = row['task']
        _select_preset_goal(session, task)
        rgb, intrinsics = session.goal_rgb, session.goal_K
        identity = sha256(rgb.tobytes()).hexdigest()
        if identity != row['goal_rgb_sha256']:
            raise ValueError('Single-view and two-view experiments used different primary images')
        extra = second_image(session, task)
        pairs[_image_key(rgb, intrinsics)] = extra
        recovery = measure(localize_pair, rgb, intrinsics, session.goal_marker)
        result = dict(row, second_view=recovery, second_rgb_sha256=sha256(extra.tobytes()).hexdigest(),
                      yaw_offset_rad=YAW_OFFSET_RAD)
        evaluations.append(result)
        print(json.dumps(dict(result, stage='second_probe'), allow_nan=False), flush=True)
    (output / 'two-view-probes.json').write_text(json.dumps(evaluations, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    probes_by_id = {row['task']['id']: row for row in rejected}
    spec = dict(checkpoints=checkpoints, configs=configs, yaw_offset_rad=YAW_OFFSET_RAD,
                prior_sha256=sha256(prior_path.read_bytes()).hexdigest(),
                matcher_sha256=sha256(Path(goal_second_view.__file__).read_bytes()).hexdigest())
    digest = sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    expected = {(row['task_id'], row['training_seed'], row['policy_arm'], v) for row in prior for v in VARIANTS}
    destination = output / 'two-view-navigation.jsonl'
    stored = read_rows(destination) if destination.exists() else []
    results = {result_key(row): row for row in stored}
    if (len(stored) != len(results) or not set(results) <= expected
            or any(row['protocol_sha256'] != digest for row in stored)):
        raise ValueError('Unexpected existing two-view navigation trial')

    with patch.object(database, 'localize_frame', live), patch.object(database, 'localize_goal', localize_pair):
        for control in prior:
            task_id, seed, arm, _ = result_key(control)
            key = task_id, seed, arm, VARIANTS[1]
            probe = probes_by_id[task_id]
            task = dict(probe['task'], start=control['start'])
            if control['checkpoint_sha256'] != checkpoints[seed][arm] or task['goal'] != control['goal']:
                raise ValueError('Two-view navigation must use the same model and route as the control')
            results.setdefault(result_key(control), dict(control, reused=True, protocol_sha256=digest,
                                                         previous_protocol_sha256=control['protocol_sha256']))
            if key in results:
                continue
            events = []

            def record(event):
                events.append(dict(event, sim_time_s=session.step_index * session.control_period))

            with relock_with_guard(session, configs[seed][arm], record):
                trial = _evaluate_case(session, configs[seed][arm], policies[seed][arm], probe['test_seed'], probe['case'],
                                       task, protocol['max_sim_seconds'])
            if session.placement_contact or session.placement_fallen:
                raise ValueError('Unexpected contact or fall after a clear placement')
            trial.update(task_id=task_id, test_seed=probe['test_seed'], case=probe['case'], split=probe['split'],
                         policy_arm=arm, variant=VARIANTS[1], training_seed=seed, start=task['start'], goal=task['goal'],
                         reused=False, intervention_events=events, arrival_events=session.arrival_events,
                         checkpoint_sha256=checkpoints[seed][arm], protocol_sha256=digest, **protocol['arms'][arm])
            results[key] = trial
            _save_progress(destination, results)
            brief = {k: v for k, v in trial.items() if k not in ('intervention_events', 'arrival_events')}
            print(json.dumps(dict(brief, stage='second_navigation'), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='completed single-photo study directory')
    args = parser.parse_args()
    run(args.study, args.output)


if __name__ == '__main__':
    main()
