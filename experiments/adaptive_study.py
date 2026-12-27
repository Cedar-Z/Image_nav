"""Screen on archived exit routes, then compare three arms on unseen tasks."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from go2_gs_image_nav.experiments import adaptive, exit_study as es, exit_fix

ds = es.ds
OUT = ds.ROOT/'runs/adaptive-study'
LOCK = OUT/'protocol.json'
DEV = (0, 1, 2, 9, 10, 15)
NEW = [(609101,4),(613101,5),(622101,5),(620101,3),(629101,4),(624101,2),
       (633101,3),(624101,3),(600101,2),(600101,3)]
ARMS = {'C':'5hz','D':'10hz'}
CANDIDATES = {'near70':.7, 'near50':.5}


def inputs():
    return {str(f.relative_to(ds.ROOT)):ds.digest(f) for f in (
        Path(__file__).resolve(), Path(adaptive.__file__), Path(exit_fix.__file__),
        es.LOCK, es.OUT/'selection.json', ds.ROOT/'gsnav/guide.py', ds.ROOT/'gsnav/navigator.py',
        *[ds.ROOT/f for f in es.ps.inputs()])}


def archived(i, name):
    stage = 'dev' if i<5 else 'retain' if i<10 else 'test'
    path = es.OUT/stage/f'{i:02d}'/f'{name}-pair.json'
    r = ds.read(path)
    assert r['algorithm']==ds.digest(Path(exit_fix.__file__)) and r['protocol']==ds.digest(es.LOCK)
    return r


def prepare():
    old = ds.read(es.LOCK)
    assert old['inputs']==es.ps.inputs() and ds.read(es.OUT/'selection.json')['setting']=='pair'
    scene = ds.Scene(ds.load_config())
    m = scene.map
    routes = [dict(old['routes'][i], source=i, group='dev') for i in DEV]
    seen = old['routes'] + ds.read(es.ps.LOCK)['routes'] + ds.read(ds.OUT/'protocol.json')['routes']
    for root in (ds.ROOT/'assets/gsnav/training',ds.STUDY/'data/5hz-4frames',ds.STUDY/'data/10hz-7frames'):
        for split in ('train','validation'):
            seen.extend(e['task'] for e in ds.read(root/split/'manifest.json')['episodes'])
    prior = {ds._route_cells(m,t) for t in seen}
    for k,(seed,case) in enumerate(NEW):
        t = scene.tasks(seed,case+1)[case]
        cells = ds._route_cells(m,t)
        assert cells not in prior and all(s['id']!=t['id'] for s in seen)
        assert min(m.clearance[c] for c in cells)>=.45
        path = scene.planner.path(t['start'][:2],t['goal'][:2])
        axis = es.ps.passage.passage_axis(m,path)
        if k<8:
            a,b = t['start'][1],t['goal'][1]
            assert min(a,b)<-1.78 and max(a,b)>-.69 and (a>b)==bool(k%2)
            assert axis is not None and abs(path[np.argmin(abs(path[:,1]+1.3)),0]+10.825)<.15
        else:
            assert axis is None and min(m.clearance[tuple(m.cells(path).T)])>.40
        routes.append(dict(t,test_seed=seed,case=case,group='door' if k<8 else 'open'))
        prior.add(cells)
        seen.append(t)
    ds.save(LOCK,dict(routes=routes,door=old['door'],inputs=inputs(),profiles=ARMS,options=CANDIDATES,
        limit_s=45.,success_m=.22,ranking=['fewest newly unsafe','clean arrivals','clean passages',
        'fewest false stops','fewest timeouts','prefer 0.7 m'],test=['fixed','look','full'],
        weights={name:archived(0,name)['checkpoint_sha256'] for name in ARMS}))
    print('Locked',len(routes),'routes')


def file(i,name,mode):
    return OUT/f'{i:02d}'/f'{name}-{mode}.json'


def checked(p,i,name,mode):
    t = p['routes'][i]
    if t['group']=='dev' and mode=='fixed':
        r = archived(t['source'],name)
    else:
        r = ds.read(file(i,name,mode))
        assert r['protocol']==ds.digest(LOCK) and (r['mode'],r['index'])==(mode,i)
    assert r['checkpoint_sha256']==p['weights'][name] and r['task_id']==t['id']
    assert r['sensor_hz']==(5 if name=='C' else 10) and r['name']==name
    assert r['goal_radius_m']==.22 and r['elapsed_s']<=45
    assert r['clean']==(r['controller_status']=='reached' and r['actual_remaining_m']<=.22
                        and not r['contact'] and not r['fallen'])
    return r


def select(p):
    scores = {}
    for mode,near in CANDIDATES.items():
        pairs = [(checked(p,i,n,'fixed'),checked(p,i,n,mode)) for i in range(len(DEV)) for n in ARMS]
        scores[mode] = [-sum((r['contact'] or r['fallen']) and not (b['contact'] or b['fallen']) for b,r in pairs),
            sum(r['clean'] for _,r in pairs),sum(r['door_clean'] for _,r in pairs),
            -sum(r['reason']=='estimated_arrival_outside_goal' for _,r in pairs),
            -sum(r['reason']=='simulation_time_limit' for _,r in pairs),near]
    choice = max(scores,key=scores.get)
    ds.save(OUT/'selection.json',dict(protocol=ds.digest(LOCK),scores=scores,choice=choice))
    print(scores,choice)


def run(p,stage,indices):
    if stage=='dev':
        modes=CANDIDATES
    elif stage=='fixed':
        modes={'fixed':None}
    else:
        choice=ds.read(OUT/'selection.json')
        assert choice['protocol']==ds.digest(LOCK)
        modes=dict.fromkeys(('look','full'),CANDIDATES[choice['choice']])
    todo=[]
    for i in indices:
        assert (p['routes'][i]['group']=='dev')==(stage=='dev')
        for name,arm in ARMS.items():
            for mode,near in modes.items():
                if file(i,name,mode).exists():
                    checked(p,i,name,mode)
                else:
                    todo.append((i,name,arm,mode,near))
    if not todo:
        return
    cfg=ds.load_config()
    assert cfg==ds.params(cfg,ds.DEFAULT)
    assert ds.digest(Path(cfg['prepared'])/'navigation.npz')==ds.read(ds.OUT/'protocol.json')['physics']
    s=ds.Session(cfg,0,start=p['routes'][indices[0]]['start'])
    ds._attach_association_caches(s.navigator.database)
    verified=ds.verified_associations(s.navigator.database,cfg['gsnav']['localization']['depth_alignment_weight'])
    models={}
    for i,name,arm,mode,near in todo:
        t=p['routes'][i]
        if arm not in models:
            config=ds.load_config()
            ds.improved.configure(config,arm)
            models[arm]=(config,ds._new_policy(config,config['local_policy']['checkpoint']))
        config,policy=models[arm]
        ds.bind(s,config,ds.DEFAULT)
        events=[]
        ctx=(exit_fix.post_passage(s,'pair',events.append) if near is None else
             adaptive.adaptive(s,near,events.append,braking=mode!='look'))
        with es.ps.passage.alignment(s.navigator,'steer',events.append),ctx:
            r=ds.trial(s,config,policy,t,True,verified,p['door'])
        assert s.navigator.stopping_radius==.22 and config['local_policy']['lookahead_m']==.9
        r['events'].extend(events)
        r.update(mode=mode,index=i,name=name,task_id=t['id'],sensor_hz=config['rates']['sensor_hz'],
                 protocol=ds.digest(LOCK),near=near)
        if mode!='fixed':
            b=checked(p,i,name,'fixed')
            assert r['trace'][0]==b['trace'][0] and r['goal_marker']==b['goal_marker']
        ds.save(file(i,name,mode),r)
        checked(p,i,name,mode)
        print(i,name,mode,int(r['door_clean']),int(r['clean']),int(r['contact']),r['reason'],
              round(r['actual_remaining_m'],3),round(r['tick_wall_s'],1),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','dev','fixed','select','test'))
    cli.add_argument('indices',type=int,nargs='*')
    args=cli.parse_args()
    if args.stage=='prepare':
        prepare()
    else:
        protocol=ds.read(LOCK)
        assert protocol['inputs']==inputs()
        if args.stage=='select':
            select(protocol)
        else:
            default=range(len(DEV)) if args.stage=='dev' else range(len(DEV),len(protocol['routes']))
            run(protocol,args.stage,args.indices or list(default))
