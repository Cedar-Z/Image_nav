"""Controlled post-passage pose and braking study. Only the evaluator sees truth."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

from go2_gs_image_nav.experiments import passage_study as ps

ds=ps.ds
OUT=ds.ROOT/'runs/exit-study'
LOCK=OUT/'protocol.json'
FRESH=[(551101,7),(572101,7),(552101,2),(586101,4),(564101,7),(589101,4)]
# All four known false stops, one late stop, a close success, then retention routes.
OLD=[('regression',0),('dev',0),('dev',3),('test',11),('dev',4),
     ('dev',1),('dev',2),('dev',5),('test',6),('test',7)]
NAMES=ps.PROFILES
MODES=['pair','settle']


def prepare():
    old=ds.read(ds.OUT/'protocol.json')
    prior=ds.read(ps.LOCK)
    assert ps.inputs()==prior['inputs'] and ds.read(ps.OUT/'selection.json')['setting']=='steer'
    scene=ds.Scene(ds.load_config())
    m=scene.map
    routes=[]
    for stage,index in OLD:
        t=old['routes'][10+index] if stage=='regression' else prior['routes'][index]
        routes.append(dict(t,previous=[stage,index]))
    seen=old['routes']+prior['routes']
    for root in (ds.ROOT/'assets/gsnav/training',ds.STUDY/'data/5hz-4frames',ds.STUDY/'data/10hz-7frames'):
        for split in ('train','validation'):
            seen.extend(e['task'] for e in ds.read(root/split/'manifest.json')['episodes'])
    cc,_=ds.label(m.free & (m.clearance>.36))
    major=set(np.argsort(np.bincount(cc.ravel())[1:])[-2:]+1)
    for seed,case in FRESH:
        t=scene.tasks(seed,case+1)[case]
        cells=ds._route_cells(m,t)
        assert not any(t['id']==x['id'] or cells==ds._route_cells(m,x) for x in seen)
        assert {cc[c] for c in cells}==major and min(m.clearance[c] for c in cells)>=.45
        a,b=t['start'][1],t['goal'][1]
        assert min(a,b)<-1.78 and max(a,b)>-.69
        assert abs(a+1.30)>.90 and .61<=abs(b+1.30)<=1.30
        path=scene.planner.path(t['start'][:2],t['goal'][:2])
        assert abs(path[np.argmin(abs(path[:,1]+1.3)),0]+10.825)<.15
        routes.append(dict(test_seed=seed,case=case,split='fresh',**t))
        seen.append(t)
    assert sum(r['start'][1]<-1.3 for r in routes[10:])==3
    ds.save(LOCK,dict(routes=routes,door=old['door'],defaults=old['defaults'],profiles=NAMES,
        development=list(range(5)),retention=list(range(5,10)),test=list(range(10,16)),
        methods=MODES,ranking=['no additional contacts/falls','clean arrivals','fewer false stops',
                               'fewer timeouts','clean crossings','fewer alignment calls'],
        seed=71,prior=ds.digest(ps.LOCK),runner=ds.digest(Path(__file__)),inputs=ps.inputs(),
        limit_s=45.,success_m=.22))
    print('Locked 5 development, 5 retention and 6 fresh routes.')


def old_path(t,name):
    stage,i=t['previous']
    return ps.OUT/stage/f'{i:02d}'/(name+('.json' if stage=='regression' else '-steer.json'))


def run(stage,indices):
    p=ds.read(LOCK)
    assert p['prior']==ds.digest(ps.LOCK) and p['inputs']==ps.inputs() and p['runner']==ds.digest(Path(__file__))
    assert indices and all(i in p[dict(base='test',dev='development',test='test',retain='retention')[stage]] for i in indices)
    if stage=='base':
        modes=['base']
        algorithm=None
    else:
        from go2_gs_image_nav.experiments import exit_fix
        algorithm=ds.digest(Path(exit_fix.__file__))
        if stage=='dev':
            modes=MODES
        else:
            choice=ds.read(OUT/'selection.json')
            assert choice['protocol']==ds.digest(LOCK) and choice['algorithm']==algorithm
            modes=[choice['setting']]
    todo=[]
    for i in indices:
        for mode in modes:
            for name,arm in NAMES.items():
                dest=OUT/stage/f'{i:02d}'/f'{name}-{mode}.json'
                if dest.exists():
                    cached=ds.read(dest)
                    assert cached['protocol']==ds.digest(LOCK) and cached['algorithm']==algorithm
                else:
                    todo.append((i,mode,name,arm,dest))
    if not todo:return
    cfg=ds.load_config()
    assert cfg==ds.params(cfg,p['defaults'])
    assert ds.digest(Path(cfg['prepared'])/'navigation.npz')==ds.read(ds.OUT/'protocol.json')['physics']
    s=ds.Session(cfg,0,start=p['routes'][indices[0]]['start'])
    ds._attach_association_caches(s.navigator.database)
    verified=ds.verified_associations(s.navigator.database,cfg['gsnav']['localization']['depth_alignment_weight'])
    models={'bundled':(cfg,s.navigator.policy)}
    assert s.navigator.policy.sha256==ds.improved.BUNDLED_SHA256
    for i,mode,name,arm,dest in todo:
        t=p['routes'][i]
        if arm not in models:
            config=ds.load_config()
            ds.improved.configure(config,arm)
            models[arm]=(config,ds._new_policy(config,config['local_policy']['checkpoint']))
        config,policy=models[arm]
        ds.bind(s,config,ds.DEFAULT)
        extra=[]
        ctx=nullcontext() if mode=='base' else exit_fix.post_passage(s,mode,extra.append)
        with ps.passage.alignment(s.navigator,'steer',extra.append),ctx:
            r=ds.trial(s,config,policy,t,True,verified,p['door'])
        r['events'].extend(extra)
        r.update(stage=stage,mode=mode,index=i,name=name,task_id=t['id'],sensor_hz=config['rates']['sensor_hz'],
                 algorithm=algorithm,protocol=ds.digest(LOCK))
        if i<10:
            base=ds.read(old_path(t,name))
            assert r['checkpoint_sha256']==base['checkpoint_sha256'] and r['task_id']==base['task_id']
            assert r['trace'][0]==base['trace'][0] and r['goal_marker']==base['goal_marker']
        ds.save(dest,r)
        print(i,mode,name,int(r['door_clean']),int(r['clean']),int(r['contact']),round(r['actual_remaining_m'],3),
              r['reason'],[(e['decision'],e.get('after_cm')) for e in extra if e['event']=='exit_pose'][:10],flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','base','dev','test','retain'))
    cli.add_argument('indices',type=int,nargs='*')
    args=cli.parse_args()
    if args.stage=='prepare':prepare()
    else:run(args.stage,args.indices)
