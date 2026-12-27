"""Paired Go2 startup trials. Keep requested XY and goals locked across arms."""
import argparse
from pathlib import Path
from unittest.mock import patch

import cv2
import mujoco
import numpy as np

from go2_gs_image_nav.experiments import goal_study as prior, goal_edge, startup
from evaluate import _memoize, _image_key

ds = prior.ds
OUT = ds.ROOT/'runs/start-study'
LOCK = OUT/'protocol.json'
# Diagnostic, previous controls, new contact cases, new near-boundary cameras.
OLD = [4,15,7,6,11]
CONTACT = [(1703101,6),(1704101,7),(1705101,1),(1731101,6)]
NEAR = [(1700101,7),(1712101,0),(1713101,2)]


def inputs():
    files = [prior.LOCK, Path(prior.__file__), Path(__file__).resolve(), Path(startup.__file__),
             Path(goal_edge.__file__), goal_edge.CACHE, ds.ROOT/'gsnav/live_sim.py',
             ds.ROOT/'gsnav/quadruped.py', ds.ROOT/'experiments/frame_rate/evaluate.py']
    return {**prior.inputs(), **{str(f.relative_to(ds.ROOT)):ds.digest(f) for f in files}}


def prepare():
    prev = ds.read(prior.LOCK)
    assert prev['inputs']==prior.inputs()
    scene = ds.Scene(ds.load_config())
    seen = list(prev['routes'])+ds.read(ds.STUDY/'held_out_routes.json')
    for f in [prior.prev.LOCK, prior.prev.prior.LOCK, prior.prev.prior.prior.LOCK, prior.prev.es.LOCK,
              prior.prev.es.ps.LOCK, ds.OUT/'protocol.json']:
        seen.extend(ds.read(f)['routes'])
    for split in ('train','validation'):
        seen.extend(e['task'] for e in ds.read(ds.ROOT/'assets/gsnav/training'/split/'manifest.json')['episodes'])
    blocked = {ds._route_cells(scene.map,t) for t in seen}
    routes = [dict(prev['routes'][i],origin=i,group='known' if k<3 else 'control') for k,i in enumerate(OLD)]
    for pairs, group in [(CONTACT,'contact'),(NEAR,'near')]:
        for seed,case in pairs:
            t = scene.tasks(seed,case+1)[case]
            pair = ds._route_cells(scene.map,t)
            assert pair not in blocked and all(t['id']!=r['id'] for r in seen)
            blocked.add(pair)
            routes.append(dict(t,group=group,test_seed=seed,case=case))
    ds.save(LOCK,dict(routes=routes,profiles=prev['profiles'],weights=prev['weights'],door=prev['door'],
                      success_m=.22,limit_s=45.,inputs=inputs(),startup_accuracy_m=.10))
    print('Locked',len(routes),'routes')


def trial(s,cfg,policy,t,lookup,gate,mode):
    starts, hits = [], []
    s.startup = startup.Startup(starts.append) if mode=='safe' else None
    state = {}
    reset,step = s.reset,mujoco.mj_step
    def reset_record():
        reset()
        state.update(settled_contact=bool(s.plant.contact),settled_fall=bool(s.plant.fallen),
                     settled_pose=s.plant.xyyaw.tolist(),requested=s.plant.start.tolist())
    def watch(model,data):
        step(model,data)
        if state and not hits:
            for c in data.contact[:data.ncon]:
                if c.geom1 in s.plant.obstacles or c.geom2 in s.plant.obstacles:
                    hits.append(dict(time_s=float(data.time-.6),depth_m=float(c.dist)))
                    break
    with patch.object(s,'reset',reset_record),patch.object(mujoco,'mj_step',watch), \
            patch.object(prior.photo_stop,'PHOTO_RADIUS',.22):
        row = prior.prev.trial(s,cfg,policy,t,lookup,gate,'check')
    assert state['requested']==t['start']
    if s.startup is not None and s.startup.blocked:
        row['failure_stage']='spawn'
    row.update(state, startup=starts, first_live_contact=hits[0] if hits else None)
    assert row['contact']==(state['settled_contact'] or bool(hits))
    return row


def run(indices):
    p=ds.read(LOCK)
    assert p['inputs']==inputs()
    cfg=ds.load_config()
    assert cfg==ds.params(cfg,ds.DEFAULT)
    assert ds.digest(Path(cfg['prepared'])/'navigation.npz')==ds.read(ds.OUT/'protocol.json')['physics']
    s=ds.Session(cfg,0,start=p['routes'][indices[0]]['start'])
    db=s.navigator.database
    ds._attach_association_caches(db)
    goal,frame=ds.verified_associations(db,cfg['gsnav']['localization']['depth_alignment_weight'])
    models={}
    for i in indices:
        t=p['routes'][i]
        events=[]
        def lookup(rgb,K):
            return goal_edge.recover(goal,db.atlas,s.navigator.map,rgb,K,events.append)
        cached=_memoize(lookup,_image_key)
        for mode in ('base','safe'):
            for name,arm in p['profiles'].items():
                out=OUT/f'{i:02d}'/f'{name}-{mode}.json'
                if out.exists():
                    assert ds.read(out)['protocol']==ds.digest(LOCK)
                    continue
                if arm not in models:
                    config=ds.load_config()
                    ds.improved.configure(config,arm)
                    models[arm]=config,ds._new_policy(config,config['local_policy']['checkpoint'])
                config,policy=models[arm]
                ds.bind(s,config,ds.DEFAULT)
                r=trial(s,config,policy,t,(cached,frame),p['door'],mode)
                if mode=='base' and 'origin' in t:
                    ref=ds.read(prior.OUT/f"{t['origin']:02d}"/f'{name}-recover.json')
                    assert all(r[k]==ref[k] for k in ('goal_marker','photo_xy','trace','reason','contact','fallen'))
                assert r['checkpoint_sha256']==p['weights'][name]
                r.update(mode=mode,index=i,name=name,task_id=t['id'],sensor_hz=config['rates']['sensor_hz'],
                         protocol=ds.digest(LOCK),goal_events=list(events))
                ds.save(out,r)
                print(i,name,mode,(r['startup'] or [{}])[0].get('yaw_deg'),r['settled_contact'],
                      r['initial_localization_error_m'],r['reason'],round(r['actual_remaining_m'],3),
                      r['contact'],flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','run'))
    cli.add_argument('indices',type=int,nargs='*')
    args=cli.parse_args()
    if args.stage=='prepare':
        prepare()
    else:
        run(args.indices or list(range(len(ds.read(LOCK)['routes']))))
