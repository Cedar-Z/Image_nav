"""Matched passage-alignment experiment, separate from the frozen parameter study."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

from go2_gs_image_nav.experiments import door_study as ds, passage

OUT = ds.ROOT/'runs/passage-study'
LOCK = OUT/'protocol.json'
PROFILES = {'B': 'bundled', 'C': '5hz', 'D': '10hz'}
PRESETS = [(406101,2),(440101,6),(413101,0),(460101,7),(413101,5),(473101,0)]
MODES = ('aim','steer')


def inputs():
    return {f:ds.digest(ds.ROOT/f) for f in (
        'runs/door-study/protocol.json', 'experiments/door_study.py',
        'experiments/passage.py','experiments/passage_study.py',
        'experiments/improved.py','config/baseline.json','runs/ab-task-study/models_summary.json')}


def prepare():
    old = ds.read(ds.OUT/'protocol.json')
    scene = ds.Scene(ds.load_config())
    m = scene.map
    seen = list(old['routes'])
    for root in (ds.ROOT/'assets/gsnav/training',ds.STUDY/'data/5hz-4frames',ds.STUDY/'data/10hz-7frames'):
        for split in ('train','validation'):
            seen.extend(e['task'] for e in ds.read(root/split/'manifest.json')['episodes'])
    labels, _ = ds.label(m.free & (m.clearance > .36))
    largest = set(np.argsort(np.bincount(labels.ravel())[1:])[-2:]+1)
    routes = old['routes'][4:10]
    for seed,case in PRESETS:
        t = scene.tasks(seed,case+1)[case]
        pair = ds._route_cells(m,t)
        assert not any(s['id']==t['id'] or ds._route_cells(m,s)==pair for s in seen)
        assert {labels[c] for c in pair}==largest and min(m.clearance[c] for c in pair)>=.45
        a,b = t['start'][1], t['goal'][1]
        assert min(a,b)<-1.78 and max(a,b)>-.69
        path=scene.planner.path(t['start'][:2], t['goal'][:2])
        assert abs(path[np.argmin(abs(path[:,1]+1.30)),0]+10.825)<.15
        routes.append(dict(test_seed=seed,case=case,split='fresh',**t))
        seen.append(t)
    ds.save(LOCK,dict(inputs=inputs(),profiles=PROFILES,settings=list(MODES),door=old['door'],
              routes=routes,development=list(range(6)),confirmation=list(range(6,12)),
              score=['total clean crossings','clean arrivals','negative contacts or falls','negative false stops'],
              description='First six are previous test routes reused for development. Six fresh routes kept separate.'))
    print('Locked six development and six new routes')


def run(stage,indices):
    p=ds.read(LOCK)
    old=ds.read(ds.OUT/'protocol.json')
    assert inputs()==p['inputs']
    assert all(i in p['development' if stage=='dev' else 'confirmation'] for i in indices)
    if stage=='dev':
        modes=MODES
    elif stage=='base':
        modes=['base']
    elif stage=='test':
        choice=ds.read(OUT/'selection.json')
        assert choice['protocol']==ds.digest(LOCK)
        modes=[choice['setting']]
        assert modes[0] in MODES
    else:
        raise ValueError(stage)
    cfg=ds.load_config()
    assert ds.params(cfg,ds.DEFAULT)==cfg
    assert ds.digest(Path(cfg['prepared'])/'navigation.npz')==old['physics']
    todo=[]
    for i in indices:
        for mode in modes:
            for name,profile in PROFILES.items():
                dest=OUT/stage/f'{i:02d}'/f'{name}-{mode}.json'
                if not dest.exists():
                    todo.append((i,mode,name,profile,dest))
                else:
                    assert ds.read(dest)['protocol']==ds.digest(LOCK)
    if not todo:
        return
    s=ds.Session(cfg,0,start=p['routes'][indices[0]]['start'])
    ds._attach_association_caches(s.navigator.database)
    verified=ds.verified_associations(s.navigator.database,cfg['gsnav']['localization']['depth_alignment_weight'])
    models={'bundled':(cfg,s.navigator.policy)}
    assert s.navigator.policy.sha256==old['original']==ds.improved.BUNDLED_SHA256
    for i,mode,name,profile,dest in todo:
        t=p['routes'][i]
        if profile not in models:
            model_cfg=ds.load_config()
            ds.improved.configure(model_cfg,profile)
            models[profile]=(model_cfg,ds._new_policy(model_cfg,model_cfg['local_policy']['checkpoint']))
        model_cfg,policy=models[profile]
        ds.bind(s,model_cfg,ds.DEFAULT)
        extra=[]
        ctx=nullcontext() if mode=='base' else passage.alignment(s.navigator,mode,extra.append)
        with ctx:
            row=ds.trial(s,model_cfg,policy,t,True,verified,p['door'])
        row['events'].extend(extra)
        row.update(protocol=ds.digest(LOCK),index=i,task_id=t['id'],name=name,mode=mode,
                   stage=stage,sensor_hz=model_cfg['rates']['sensor_hz'])
        if i<6:
            r=ds.read(ds.OUT/'confirm'/f'{i+4:02d}'/(name+'.json'))
            assert r['checkpoint_sha256']==row['checkpoint_sha256'] and r['task_id']==row['task_id']
            assert r['goal_marker']==row['goal_marker'] and r['trace'][0]==row['trace'][0]
        ds.save(dest,row)
        print(i,mode,name,int(row['door_clean']),int(row['clean']),int(row['contact']),
              round(row['actual_remaining_m'],3),row['reason'],extra[0]['active'] if extra else '-',flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','dev','base','test'))
    cli.add_argument('indices',type=int,nargs='*')
    args=cli.parse_args()
    if args.stage=='prepare':
        prepare()
    else:
        run(args.stage,args.indices)
