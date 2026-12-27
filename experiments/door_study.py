"""Matched doorway runs. Use the original Scene for task generation and physics."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
from scipy.ndimage import label

from go2_gs_image_nav.configuration import load_config
from go2_gs_image_nav.gsnav.live_sim import Session
from go2_gs_image_nav.gsnav.scene import Scene
from go2_gs_image_nav.experiments import improved
from go2_gs_image_nav.experiments.door_map import apply_margin

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/frame_rate'))
from evaluate import _attach_association_caches, _evaluate_case, _new_policy, _route_cells
from trial_localization import verified_associations
from visual_relock import visual_relock
from uncertainty_guard import uncertainty_guard
from stale_odometry_scale import stale_odometry_scale
from guarded_arrival import guarded_arrival

OUT = ROOT / 'runs/door-study'
PRESETS = [(309101,0),(298101,0),(317101,1),(292101,2),(304101,4),
           (313101,3),(285101,5),(322101,3),(293101,7),(284101,5)]
DEFAULT = dict(lookahead=.9, refresh=.25, weight=8., continuity=1.4, margin=.04)
GRID = dict(lookahead=[.5,.7,1.1], refresh=[.1,.15], weight=[4.,12.,16.],
            continuity=[.5,1.,2.], margin=[.02,.03])
STUDY = ROOT / 'runs/ab-task-study'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def save(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f'Conflicting experiment inputs or results at {path}')
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=1)+'\n',encoding='utf8')
    temp.replace(path)


def prepare():
    scene = Scene(load_config())
    m = scene.map
    old = read(STUDY/'held_out_routes.json')
    blocked = [e['task'] for split in ['train','validation']
               for e in read(ROOT/'assets/gsnav/training'/split/'manifest.json')['episodes']]
    for arm in ['5hz-4frames','10hz-7frames']:
        for split in ['train','validation']:
            blocked.extend(e['task'] for e in read(STUDY/'data'/arm/split/'manifest.json')['episodes'])
    seen = {_route_cells(m,t) for t in blocked+old}
    seen_ids = {t['id'] for t in blocked+old}
    cc, _ = label(m.free & (m.clearance > .36))
    major = set(np.argsort(np.bincount(cc.ravel())[1:])[-2:]+1)
    routes = []
    for n,(seed,i) in enumerate(PRESETS):
        t = scene.tasks(seed,i+1)[i]
        cells = _route_cells(m,t)
        assert t['id'] not in seen_ids and cells not in seen
        assert {cc[c] for c in cells} == major and min(m.clearance[c] for c in cells) >= .45
        a,b = t['start'][1],t['goal'][1]
        assert min(a,b) < -1.78 and max(a,b) > -.69
        path = scene.planner.path(t['start'][:2], t['goal'][:2])
        neck = path[np.argmin(abs(path[:,1]+1.30))]
        assert abs(neck[0]+10.825) < .15
        seen.add(cells)
        seen_ids.add(t['id'])
        routes.append(dict(test_seed=seed,case=i,split='tune' if n<4 else 'test',**t))
    routes += [dict(split='regression',**t) for t in old]
    locked = dict(config=digest(ROOT/'config/baseline.json'), physics=digest(Path(scene.config['prepared'])/'navigation.npz'),
                  runner=digest(Path(__file__)), map_tool=digest(ROOT/'experiments/door_map.py'),
                  improved=digest(ROOT/'experiments/improved.py'), models=digest(STUDY/'models_summary.json'),
                  original=digest(Path(scene.config['local_policy']['checkpoint'])), defaults=DEFAULT, grid=GRID,
                  routes=routes, seed=71, limit_s=45., success_m=.22,
                  door=dict(center=[-10.825,-1.30],half_width=.43,exit_distance=.45))
    save(OUT/'protocol.json',locked)
    print('Locked',len(routes),'routes')


def params(config, values):
    cfg = deepcopy(config)
    opts = cfg['gsnav']
    cfg['local_policy'].update(lookahead_m=values['lookahead'], subgoal_refresh_m=values['refresh'])
    opts['route_action_prior']['weight'] = values['weight']
    opts['turn_continuity_log_weight'] = values['continuity']
    return cfg


def bind(s, cfg, values):
    nav = s.navigator
    s.config = nav.config = cfg
    nav.route_action_prior = cfg['gsnav']['route_action_prior']
    nav.turn_continuity = cfg['gsnav']['turn_continuity_log_weight']
    nav.stopping_radius = cfg['local_policy']['stopping_radius_m']
    grid = apply_margin(s, values['margin'])
    assert nav.guide.config is cfg and grid.config.margin_m == values['margin']
    assert np.array_equal(grid.obstacles, s.scene.map.obstacles)
    assert np.array_equal(grid.floor, s.scene.map.floor)
    assert nav.stopping_radius == .22


def trial(s, cfg, policy, t, use_rules, associations, gate):
    events = []
    db = s.navigator.database
    tick = s.tick
    first_contact = None
    crossed = passed = None
    x,y = gate['center']
    sign = 1 if t['start'][1] < y else -1
    def traced_tick():
        nonlocal first_contact, crossed, passed
        tick()
        now = s.step_index*s.control_period
        if first_contact is None and s.plant.contact:
            first_contact = now
        X,Y = s.trace[-1][:2]
        if crossed is None and (Y-y)*sign >= 0 and abs(X-x) <= gate['half_width']:
            crossed = now
        if crossed is not None and passed is None and (Y-y)*sign >= gate['exit_distance']:
            passed = now

    with ExitStack() as stack:
        stack.enter_context(patch.object(s,'tick',traced_tick))
        if use_rules:
            goal,frame = associations
            stack.enter_context(patch.object(db,'localize_goal',goal))
            stack.enter_context(patch.object(db,'localize_frame',frame))
            stack.enter_context(visual_relock(s,cfg,events.append))
            stack.enter_context(uncertainty_guard(s,cfg,events.append))
            stack.enter_context(stale_odometry_scale(s,cfg,events.append,forward_scale=improved.FORWARD_SCALE))
            stack.enter_context(guarded_arrival(s,cfg,events.append))
        row = _evaluate_case(s,cfg,policy,t['test_seed'],t['case'],t,45.)
    assert row['goal_radius_m'] == .22
    clean = row['status']=='reached' and not row['contact'] and not row['fallen']
    passed_clean = (passed is not None and (first_contact is None or first_contact>passed)
                    and not (row['fallen'] and row['elapsed_s']<=passed))
    row.update(clean=clean,door_clean=passed_clean,cross_s=crossed,exit_s=passed,contact_s=first_contact,
               events=events,goal_marker=s.goal_marker.tolist(),trace=s.trace[::3],
               checkpoint_sha256=policy.sha256)
    return row


def run(plan, indices):
    protocol=read(OUT/'protocol.json')
    if (protocol['runner']!=digest(Path(__file__)) or protocol['map_tool']!=digest(ROOT/'experiments/door_map.py')
            or protocol['config']!=digest(ROOT/'config/baseline.json')
            or protocol['models']!=digest(STUDY/'models_summary.json')
            or protocol['improved']!=digest(ROOT/'experiments/improved.py')):
        raise ValueError('Study inputs changed')
    if plan=='screen':
        specs={'base':{}}
        for name,values in GRID.items():
            for v in values:
                specs[f'{name}-{v:g}']={'values':{name:v}}
        allowed=range(4)
    else:
        locked=read(OUT/(plan+'.json'))
        specs=locked['specs']
        allowed=locked['indices']
    assert all(i in allowed for i in indices)
    base=load_config()
    assert params(base,DEFAULT)==base
    assert protocol['physics']==digest(Path(base['prepared'])/'navigation.npz')
    work=[]
    for i in indices:
        for name,spec in specs.items():
            dest=OUT/plan/f'{i:02d}'/(name+'.json')
            if not dest.exists():
                work.append((i,name,spec,dest))
            else:
                prior=read(dest)
                assert prior['spec']==spec and prior['protocol']==digest(OUT/'protocol.json')
    if not work:
        print('Already complete',indices)
        return
    s=Session(base,0,start=protocol['routes'][indices[0]]['start'])
    _attach_association_caches(s.navigator.database)
    verified=verified_associations(s.navigator.database,base['gsnav']['localization']['depth_alignment_weight'])
    models={'bundled':(base,s.navigator.policy)}
    assert models['bundled'][1].sha256==protocol['original']==improved.BUNDLED_SHA256
    for i,name,spec,dest in work:
        t=protocol['routes'][i]
        arm=spec.get('model','bundled')
        if arm not in models:
            cfg=load_config()
            improved.configure(cfg,arm)
            models[arm]=(cfg,_new_policy(cfg,cfg['local_policy']['checkpoint']))
        model_cfg,policy=models[arm]
        vals={**DEFAULT,**spec.get('values',{})}
        assert set(vals)==set(DEFAULT)
        cfg=params(model_cfg,vals)
        bind(s,cfg,vals)
        result=trial(s,cfg,policy,t,spec.get('rules',False),verified,protocol['door'])
        result.update(index=i,task_id=t['id'],plan=plan,name=name,values=vals,spec=spec,
                      protocol=digest(OUT/'protocol.json'),sensor_hz=cfg['rates']['sensor_hz'])
        save(dest,result)
        print(i,name,int(result['door_clean']),int(result['clean']),int(result['contact']),
              round(result['actual_remaining_m'],3),result['reason'],flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan')
    p.add_argument('indices',type=int,nargs='*')
    args=p.parse_args()
    if args.plan=='prepare':
        prepare()
    else:
        run(args.plan,args.indices)
