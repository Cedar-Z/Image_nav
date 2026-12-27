"""Separate diagnostic on the observed goal association failure. Excluded from selection."""
from go2_gs_image_nav.experiments import exit_study as es,exit_goal,exit_fix
from evaluate import _select_preset_goal
import cv2
import numpy as np

ds=es.ds


def main():
    cv2.setNumThreads(1)
    p=ds.read(es.LOCK)
    folder=es.OUT/'diagnostic'
    if (folder/'goal.json').exists():
        saved=ds.read(folder/'goal.json')
        assert saved['algorithm']==ds.digest(ds.Path(exit_goal.__file__))
        if not saved['events'][0]['accepted'] or all((folder/(n+'.json')).exists() for n in es.NAMES):
            print('Existing goal diagnostic',saved)
            return
    cfg=ds.load_config()
    t=p['routes'][13]
    s=ds.Session(cfg,0,start=t['start'])
    db=s.navigator.database
    ds._attach_association_caches(db)
    goal,frame=ds.verified_associations(db,cfg['gsnav']['localization']['depth_alignment_weight'])
    _select_preset_goal(s,t)
    rgb=s.goal_rgb.copy()
    K=s.goal_K.copy()
    initial=goal(rgb,K)
    events=[]
    estimate=exit_goal.retry(db.atlas,s.navigator.map,rgb,K,initial,events.append)
    def error(est):
        return float(np.linalg.norm(est.T_navigation_camera[:2,3]-s.goal_marker))
    result=dict(test_seed=t['test_seed'],case=t['case'],before=error(initial),after=error(estimate),
                events=events,algorithm=ds.digest(ds.Path(exit_goal.__file__)))
    print(result,flush=True)
    if not (folder/'goal.json').exists():
        ds.save(folder/'goal.json',result)
    else:
        assert abs(saved['after']-result['after'])<1.e-6
    if estimate is initial:return
    def verified(image,intrinsics):
        assert np.array_equal(image,rgb) and np.array_equal(intrinsics,K)
        return estimate
    for name,arm in es.NAMES.items():
        if (folder/(name+'.json')).exists():
            continue
        if name=='B':
            config,policy=cfg,s.navigator.policy
        else:
            config=ds.load_config()
            ds.improved.configure(config,arm)
            policy=ds._new_policy(config,config['local_policy']['checkpoint'])
        ds.bind(s,config,ds.DEFAULT)
        extra=[]
        with es.ps.passage.alignment(s.navigator,'steer',extra.append),exit_fix.post_passage(s,'pair',extra.append):
            r=ds.trial(s,config,policy,t,True,(verified,frame),p['door'])
        r['events'].extend(extra)
        ref=ds.read(es.OUT/'test/13'/(name+'-pair.json'))
        for k in ['goal_marker','checkpoint_sha256']:
            assert r[k]==ref[k]
        assert r['trace'][0]==ref['trace'][0]
        r.update(name=name,task_id=t['id'],mode='diagnostic',protocol=ds.digest(es.LOCK))
        ds.save(folder/(name+'.json'),r)
        print(name,r['door_clean'],r['clean'],r['reason'],r['actual_remaining_m'],r['contact'],flush=True)


if __name__=='__main__':
    main()
