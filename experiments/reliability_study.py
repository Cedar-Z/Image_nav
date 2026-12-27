"""Run closed-loop paired RGB-D correction trials. Truth is logged only by the evaluator."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from go2_gs_image_nav.experiments import adaptive_study as prior

ds, es, fix = prior.ds, prior.es, prior.exit_fix
OUT = ds.ROOT/'runs/reliability-study'
LOCK = OUT/'protocol.json'
DEV = [(7,'fixed'),(6,'fixed'),(8,'fixed'),(9,'fixed'),(11,'fixed'),(13,'fixed'),
       (7,'full'),(11,'full'),(13,'full')]
NEW = [(746101,4),(702101,0),(749101,4),(763101,6),
       (763101,2),(793101,1),(775101,3),(809101,7)]
OPTIONS = ('audit','refine')


def inputs():
    return {**prior.inputs(), **{str(f.relative_to(ds.ROOT)):ds.digest(f) for f in [
        Path(__file__).resolve(), prior.LOCK, ds.ROOT/'experiments/frame_rate/terminal_rgbd.py',
        ds.ROOT/'navigator.py', ds.ROOT/'gsnav/sim_sensors.py']}}


def prepare():
    previous = ds.read(prior.LOCK)
    assert previous['inputs']==prior.inputs()
    s = ds.Scene(ds.load_config())
    m = s.map
    routes = [dict(previous['routes'][i],group='dev',source=i,stack=stack) for i,stack in DEV]
    seen = previous['routes']+ds.read(es.LOCK)['routes']+ds.read(es.ps.LOCK)['routes']+ds.read(ds.OUT/'protocol.json')['routes']
    for root in (ds.ROOT/'assets/gsnav/training',ds.STUDY/'data/5hz-4frames',ds.STUDY/'data/10hz-7frames'):
        for split in ('train','validation'):
            seen.extend(e['task'] for e in ds.read(root/split/'manifest.json')['episodes'])
    cells = {ds._route_cells(m,t) for t in seen}
    for k,(seed,case) in enumerate(NEW):
        t = s.tasks(seed,case+1)[case]
        pair = ds._route_cells(m,t)
        assert pair not in cells and all(x['id']!=t['id'] for x in seen)
        cells.add(pair)
        route = s.planner.path(t['start'][:2],t['goal'][:2])
        a,b = t['start'][1],t['goal'][1]
        assert (a>b)==bool(k%2) and min(a,b)<-1.78 and max(a,b)>-.69
        assert .61<=abs(b+1.3)<=1.35 and abs(a+1.3)>.90 and min(m.clearance[c] for c in pair)>=.45
        assert es.ps.passage.passage_axis(m,route) is not None
        assert abs(route[np.argmin(abs(route[:,1]+1.3)),0]+10.825)<.15
        routes.append(dict(t,group='test',test_seed=seed,case=case,stack='fixed'))
    ds.save(LOCK,dict(routes=routes,door=previous['door'],profiles=prior.ARMS,weights=previous['weights'],
        inputs=inputs(),methods=list(OPTIONS),success_m=.22,limit_s=45.,
        ranking=['fewest new contacts/falls','most clean arrivals','fewest false stops',
                 'fewest position degradations over 5 cm','most position improvements over 1 cm',
                 'fewest total position degradations','prefer audit']))
    print('Locked',len(routes),'route/stack combinations')


def trial(s, cfg, policy, t, verified, gate, mode, i, name):
    events=[]
    original=fix._Exit.update
    def log_update(state,now):
        before=state.nav.tracker.x.copy()
        truth=s.plant.xyyaw.copy()
        result=original(state,now)
        after=state.nav.tracker.x.copy()
        events.append(dict(event='measurement',sim_time_s=now,decision=result,truth=truth.tolist(),
                           before=before.tolist(),after=after.tolist()))
        if mode=='base' and i in (0,6,7,8) and name=='D':
            frame=state.nav.frame
            path=OUT/'debug'/f'{i}-{s.step_index}.npz'
            path.parent.mkdir(exist_ok=True,parents=True)
            np.savez(path,rgb=frame.rgb,depth_m=frame.depth_m,valid=frame.valid,K=frame.K,
                     T_odometry_base=frame.T_odometry_base,mount=state.nav.tracker.T_base_camera,
                     before=before,truth=truth)
        return result
    ctx = nullcontext()
    if mode!='base':
        from go2_gs_image_nav.experiments.reliable_pose import verification
        ctx=verification(mode,events.append)
    passage=(fix.post_passage(s,'pair',events.append) if t['stack']=='fixed' else
             prior.adaptive.adaptive(s,.7,events.append,braking=True))
    with (patch.object(fix._Exit,'update',log_update),ctx,
          es.ps.passage.alignment(s.navigator,'steer',events.append),passage):
        row=ds.trial(s,cfg,policy,t,True,verified,gate)
    row['events'].extend(events)
    return row


def dest(i,name,mode):
    return OUT/f'{i:02d}'/f'{name}-{mode}.json'


def run(p,stage,indices):
    assert inputs()==p['inputs']
    algorithm=None
    if stage=='base':
        modes=['base']
    else:
        from go2_gs_image_nav.experiments import reliable_pose
        algorithm=ds.digest(Path(reliable_pose.__file__))
        if stage=='dev':
            modes=OPTIONS
        else:
            selection=ds.read(OUT/'selection.json')
            assert selection['protocol']==ds.digest(LOCK) and selection['algorithm']==algorithm
            modes=[selection['choice']]
    todo=[]
    for i in indices:
        assert stage=='base' or p['routes'][i]['group']==stage
        for name,arm in prior.ARMS.items():
            for mode in modes:
                file=dest(i,name,mode)
                if file.exists():
                    old=ds.read(file)
                    assert old['protocol']==ds.digest(LOCK) and old['algorithm']==algorithm
                else:
                    todo.append((i,name,arm,mode,file))
    if not todo:return
    cfg=ds.load_config()
    assert cfg==ds.params(cfg,ds.DEFAULT)
    assert ds.digest(Path(cfg['prepared'])/'navigation.npz')==ds.read(ds.OUT/'protocol.json')['physics']
    s=ds.Session(cfg,0,start=p['routes'][indices[0]]['start'])
    ds._attach_association_caches(s.navigator.database)
    verified=ds.verified_associations(s.navigator.database,cfg['gsnav']['localization']['depth_alignment_weight'])
    models={}
    for i,name,arm,mode,file in todo:
        t=p['routes'][i]
        if arm not in models:
            config=ds.load_config()
            ds.improved.configure(config,arm)
            models[arm]=(config,ds._new_policy(config,config['local_policy']['checkpoint']))
        config,policy=models[arm]
        ds.bind(s,config,ds.DEFAULT)
        r=trial(s,config,policy,t,verified,p['door'],mode,i,name)
        assert r['checkpoint_sha256']==p['weights'][name] and s.navigator.stopping_radius==.22
        r.update(mode=mode,index=i,name=name,task_id=t['id'],sensor_hz=config['rates']['sensor_hz'],
                 protocol=ds.digest(LOCK),algorithm=algorithm)
        if mode=='base' and t['group']=='dev':
            ref=ds.read(prior.file(t['source'],name,t['stack']))
            assert ref['trace']==r['trace'] and ref['reason']==r['reason']
        if mode!='base':
            b=ds.read(dest(i,name,'base'))
            assert r['trace'][0]==b['trace'][0] and r['goal_marker']==b['goal_marker']
        ds.save(file,r)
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
        run(p,args.stage,args.indices or [i for i,t in enumerate(p['routes']) if args.stage in ('base',t['group'])])
