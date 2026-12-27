"""Matched 12-route evaluation from the Linux project root.
MUJOCO_GL=disable bash scripts/python.sh -u experiments/compare.py
Results are written to runs/ab-task-comparison, separate from the prior study.
Use --training-seed 72 or 73 to evaluate C and D in a separate subdirectory.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import sys
from unittest.mock import patch

from go2_gs_image_nav.gsnav import safety
from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.experiments import improved

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--training-seed', type=int, choices=(71, 72, 73), default=improved.TRAINING_SEED)
training_seed = parser.parse_args().training_seed
primary = training_seed == improved.TRAINING_SEED
root = Path(__file__).resolve().parents[1]
output = root / 'runs/ab-task-comparison'
if not primary:
    output = output / f'seed-{training_seed}'
output.mkdir(parents=True, exist_ok=True)
experiments = root / 'experiments/frame_rate'
study = improved.STUDY
sys.path.insert(0, str(experiments))

def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

from evaluate import _attach_association_caches, _evaluate_case, _held_out_cases, _new_policy, _save_progress
from trial_rgbd_tracking import load_study_context
from trial_spawn_clearance import SpawnSession
from trial_localization import verified_associations
from visual_relock import visual_relock
from uncertainty_guard import uncertainty_guard
from guarded_arrival import guarded_arrival
from stale_odometry_scale import stale_odometry_scale
from arrival_audit import audit_arrival

protocol, configs, hashes, session, policies = load_study_context(study, SpawnSession, 15101, training_seed=training_seed)
configs['bundled'] = original = load_config()
for profile, arm in (('5hz', '5hz-4frames'), ('10hz', '10hz-7frames')):
    deployed = load_config()
    improved.configure(deployed, profile, training_seed=training_seed)
    if deployed != configs[arm]:
        raise ValueError(f'Test configuration differs from --improved {profile}')
if digest(root / 'config/baseline.json') != protocol['baseline_config_sha256']:
    raise ValueError('Baseline configuration changed since training')
hashes['bundled'] = digest(original['local_policy']['checkpoint'])
if hashes['bundled'] != improved.BUNDLED_SHA256:
    raise ValueError('A/B must use the original bundled policy')
if primary:
    policies['bundled'] = _new_policy(original, original['local_policy']['checkpoint'])
db = session.navigator.database
_attach_association_caches(db)
goal, frame = verified_associations(db, original['gsnav']['localization']['depth_alignment_weight'])
calibration = root / 'runs/terminal-recovery-study/fresh-forward-scale-calibration.json'
gain = improved.FORWARD_SCALE
if calibration.exists() and json.loads(calibration.read_text())['forward_scale'] != gain:
    raise ValueError('Calibration differs from the deployed profile')
route_file = study / 'held_out_routes.json'
if digest(route_file) != protocol['held_out_sha256']:
    raise ValueError('Held-out routes changed since training')
routes = json.loads(route_file.read_text())
conditions = [('original','bundled'), ('same_weights','bundled')] if primary else []
conditions.extend([('improved_5','5hz-4frames'), ('improved_10','10hz-7frames')])
excluded = [task for split in ('train', 'validation') for task in protocol['datasets'][split]['tasks']]
cases = _held_out_cases(session.scene, protocol['test_seeds'], protocol['cases_per_seed'],
                        {task['id'] for task in excluded}, excluded)
if len(routes) != 12 or routes != [dict(test_seed=seed, case=index, **task) for seed, index, task in cases]:
    raise ValueError('The 12 held-out routes do not match the study')
meta = dict(routes=routes, conditions=conditions, training_seed_for_retrained=training_seed, hashes=hashes,
            calibration_gain=gain, calibration_sha256=digest(calibration) if calibration.exists() else None,
            protocol=protocol, improved_sha256=digest(improved.__file__),
            collection_summary_sha256=digest(study / 'collection_summary.json'),
            models_summary_sha256=digest(study / 'models_summary.json'),
            runner_sha256=digest(__file__), shield_sha256=digest(safety.__file__),
            experiment_sha256={p.name:digest(p) for p in sorted(experiments.glob('*.py'))})
dest = output/'paired.jsonl'
tag = sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
results = {}
expected = {(route['id'], variant): arm for route in routes for variant, arm in conditions}
if dest.exists():
    for line in dest.read_text().splitlines():
        row = json.loads(line)
        key = row['task_id'], row['variant']
        if (row['protocol_sha256'] != tag or key in results or expected.get(key) != row['arm']
                or row['checkpoint_sha256'] != hashes[row['arm']]
                or row['training_seed'] != (None if row['arm'] == 'bundled' else training_seed)):
            raise ValueError(f'Unexpected existing result {key} in {dest}')
        results[key] = row
(output / 'protocol.json').write_text(json.dumps(meta,indent=2))
for i,r in enumerate(routes):
    offset = i % len(conditions)
    for variant,arm in conditions[offset:] + conditions[:offset]:
        key = r['id'],variant
        if key in results:
            continue
        events, track = [], []
        def record(event):
            t = session.step_index * session.control_period
            if event['event'] == 'navigation_sample':
                track.append([t, event['actual'],event['estimate'],event['actual_remaining_m'],event['estimated_remaining_m']])
            else:
                events.append(dict(event, sim_time_s=t))
        config = configs[arm]
        with ExitStack() as stack:
            if variant != 'original':
                stack.enter_context(patch.object(db,'localize_goal',goal))
                stack.enter_context(patch.object(db,'localize_frame',frame))
                stack.enter_context(visual_relock(session,config,record))
                stack.enter_context(uncertainty_guard(session,config,record))
            observe = stack.enter_context(audit_arrival(session,record))
            if variant != 'original':
                stack.enter_context(stale_odometry_scale(session,config,observe,forward_scale=gain))
                stack.enter_context(guarded_arrival(session,config,observe))
            row = _evaluate_case(session,config,policies[arm],r['test_seed'],r['case'],r,protocol['max_sim_seconds'])
        assert row['goal_radius_m'] == protocol['success_radius_m'] == 0.22
        row.update(variant=variant,arm=arm,checkpoint_sha256=hashes[arm],protocol_sha256=tag,
                   task_id=r['id'],test_seed=r['test_seed'],case=r['case'],start=r['start'],goal=r['goal'],
                   training_seed=None if arm=='bundled' else training_seed,placement_contact=session.placement_contact,
                   goal_marker=session.goal_marker.tolist(), final_xy=session.plant.xyyaw[:2].tolist(),
                   events=events, track=track)
        results[key] = row
        _save_progress(dest,results)
        print(len(results), r['test_seed'],r['case'],variant,row['status'],row['reason'],round(row['actual_remaining_m'],4),'contact',row['contact'],flush=True)
if results.keys() != expected.keys():
    raise ValueError(f'Incomplete paired evaluation in {dest}')
