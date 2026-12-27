"""Paired study of terminal checks against the estimated camera XY."""
import argparse
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from go2_gs_image_nav.experiments import reliability_study as prior, reliable_pose
from go2_gs_image_nav.geometry import pose

ds,es,fix = prior.ds,prior.es,prior.fix
OUT=ds.ROOT/'runs/photo-study'
LOCK=OUT/'protocol.json'
OPTIONS=('check','aim')
OLD=(10,11,4)
EXTRA=[(1043101,3),(1137101,3)]
TEST=[(967101,2),(918101,7),(971101,1),(934101,1),
      (1023101,4),(1060101,5),(1030101,7),(1106101,1)]
CONTROL=[(905101,0),(920101,1)]


def inputs():
    return {**prior.inputs(), **{str(f.relative_to(ds.ROOT)):ds.digest(f) for f in [
        Path(__file__).resolve(), prior.LOCK, Path(reliable_pose.__file__),
        ds.ROOT/'experiments/frame_rate/guarded_arrival.py',ds.ROOT/'gsnav/safety.py']}}


def prepare():
    previous=ds.read(prior.LOCK)
    assert previous['inputs']==prior.inputs()
    s=ds.Scene(ds.load_config())
    m=s.map
    previous_routes=previous['routes']
    routes=[dict(previous_routes[i],group='dev',origin=i) for i in OLD]
    seen=previous_routes+ds.read(prior.prior.LOCK)['routes']+ds.read(es.LOCK)['routes']
    seen+=ds.read(es.ps.LOCK)['routes']+ds.read(ds.OUT/'protocol.json')['routes']
    for root in (ds.ROOT/'assets/gsnav/training',ds.STUDY/'data/5hz-4frames',ds.STUDY/'data/10hz-7frames'):
        for split in ('train','validation'):
            seen.extend(e['task'] for e in ds.read(root/split/'manifest.json')['episodes'])
    pairs={ds._route_cells(m,t) for t in seen}
    for group,source in [('dev',EXTRA),('test',TEST),('control',CONTROL)]:
        for k,(seed,case) in enumerate(source):
            t=s.tasks(seed,case+1)[case]
            cells=ds._route_cells(m,t)
            assert cells not in pairs and all(t['id']!=x['id'] for x in seen)
            assert min(m.clearance[c] for c in cells)>=.36
            pairs.add(cells)
            a,b=t['start'][1],t['goal'][1]
            assert (a>b)==bool(k%2) and min(a,b)<-1.78 and max(a,b)>-.69
            path=s.planner.path(t['start'][:2],t['goal'][:2])
            assert es.ps.passage.passage_axis(m,path) is not None
            assert abs(path[np.argmin(abs(path[:,1]+1.3)),0]+10.825)<.15
            routes.append(dict(t,group=group,test_seed=seed,case=case))
    for t in routes:
        photo=(pose(*t['goal'])@s.mount)[:2,3]
        gap=float(np.linalg.norm(photo-m.nearest(photo)))
        if t['group']=='control':
            assert gap==0.
        elif 'origin' not in t:
            assert .05<=gap<=.205
        t['map_offset_m']=gap
    ds.save(LOCK,dict(routes=routes,door=previous['door'],profiles=previous['profiles'],
        weights=previous['weights'],inputs=inputs(),methods=list(OPTIONS),success_m=.22,limit_s=45.,
        ranking=['fewest new contacts/falls','most clean arrivals','fewest false stops',
                 'fewest timeouts','fewest lost arrivals','prefer check']))
    print('Locked 5 development, 8 projected and 2 ordinary routes.')


def path_for(i,name,mode):
    return OUT/f'{i:02d}'/f'{name}-{mode}.json'


def trial(s,config,policy,t,verified,gate,mode):
    events=[]
    snapshots=[]
    if mode=='base':
        ctx=fix.post_passage(s,'pair',events.append)
    else:
        from go2_gs_image_nav.experiments.photo_stop import photo_stop
        ctx=photo_stop(s,mode,events.append)
    tick=s.tick
    def monitor():
        was=s.status
        tick()
        if was=='running' and s.status=='braking':
            snapshots.append(dict(time_s=(s.step_index-1)*s.control_period,
                                  position=s.navigator.tracker.x.tolist()))
    with (patch.object(s,'tick',monitor),reliable_pose.verification('refine',events.append),
          es.ps.passage.alignment(s.navigator,'steer',events.append),ctx):
        r=ds.trial(s,config,policy,t,True,verified,gate)
    r['events'].extend(events)
    nav=s.navigator
    def xy(x):return None if x is None else np.asarray(x)[:2].tolist()
    r.update(photo_xy=None if nav.goal is None else xy(nav.goal.image_position_xy),
             plan_xy=None if nav.goal is None else xy(nav.goal.navigation_position_xy),
             tracked_xy=xy(nav.tracker.x),final_xy=xy(s.plant.xyyaw),brakes=snapshots)
    return r


def run(p,stage,indices):
    assert inputs()==p['inputs']
    algorithm=None
    if stage=='base':
        modes=['base']
    else:
        from go2_gs_image_nav.experiments import photo_stop
        algorithm=ds.digest(Path(photo_stop.__file__))
        if stage=='dev':
            modes=OPTIONS
        else:
            selection=ds.read(OUT/'selection.json')
            assert selection['protocol']==ds.digest(LOCK) and selection['algorithm']==algorithm
            modes=[selection['choice']]
    todo=[]
    for i in indices:
        assert stage=='base' or (stage=='dev')==(p['routes'][i]['group']=='dev')
        for name,arm in p['profiles'].items():
            for mode in modes:
                f=path_for(i,name,mode)
                if f.exists():
                    old=ds.read(f)
                    assert old['protocol']==ds.digest(LOCK) and old['algorithm']==algorithm
                else:
                    todo.append((i,name,arm,mode,f))
    if not todo:return
    cfg=ds.load_config()
    assert cfg==ds.params(cfg,ds.DEFAULT)
    assert ds.digest(Path(cfg['prepared'])/'navigation.npz')==ds.read(ds.OUT/'protocol.json')['physics']
    s=ds.Session(cfg,0,start=p['routes'][indices[0]]['start'])
    ds._attach_association_caches(s.navigator.database)
    verified=ds.verified_associations(s.navigator.database,cfg['gsnav']['localization']['depth_alignment_weight'])
    models={}
    for i,name,arm,mode,f in todo:
        t=p['routes'][i]
        if arm not in models:
            config=ds.load_config()
            ds.improved.configure(config,arm)
            models[arm]=(config,ds._new_policy(config,config['local_policy']['checkpoint']))
        config,policy=models[arm]
        ds.bind(s,config,ds.DEFAULT)
        r=trial(s,config,policy,t,verified,p['door'],mode)
        assert r['checkpoint_sha256']==p['weights'][name] and s.navigator.stopping_radius==.22
        r.update(mode=mode,index=i,name=name,task_id=t['id'],sensor_hz=config['rates']['sensor_hz'],
                 protocol=ds.digest(LOCK),algorithm=algorithm)
        if mode=='base' and 'origin' in t:
            ref=ds.read(prior.dest(t['origin'],name,'refine'))
            assert ref['trace']==r['trace'] and ref['reason']==r['reason']
        if mode!='base':
            ref=ds.read(path_for(i,name,'base'))
            for k in ('goal_marker','photo_xy','plan_xy','initial_localization_error_m'):
                assert r[k]==ref[k],(i,name,k)
            assert r['trace'][0]==ref['trace'][0]
        ds.save(f,r)
        print(i,name,mode,int(r['door_clean']),int(r['clean']),int(r['contact']),r['reason'],
              round(r['actual_remaining_m'],3),round(r['tick_wall_s'],1),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','dev','base','test'))
    cli.add_argument('indices',type=int,nargs='*')
    args=cli.parse_args()
    if args.stage=='prepare':
        prepare()
    else:
        p=ds.read(LOCK)
        run(p,args.stage,args.indices or [i for i,t in enumerate(p['routes'])
                                         if args.stage=='base' or (args.stage=='dev')==(t['group']=='dev')])
