"""Re-run both frequencies only where the primary search reported no fit."""
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from go2_gs_image_nav.experiments import goal_study as study, goal_edge as edge
from evaluate import _memoize, _image_key

ds, OUT = study.ds, study.OUT


def run():
    p = ds.read(study.LOCK)
    assert study.inputs()==p['inputs']
    cases = []
    for i in range(len(p['routes'])):
        r = ds.read(OUT/f'{i:02d}/C-recover.json')
        if r['recovery'] and r['recovery'][0]['decision']=='no_fit':
            cases.append(i)
    if not cases:
        return
    tags = dict(protocol=ds.digest(study.LOCK), algorithm=ds.digest(Path(edge.__file__)),
                atlas=ds.digest(edge.CACHE), runner=ds.digest(Path(__file__)))
    ds.save(OUT/'extra/protocol.json',dict(tags,indices=cases))
    s = ds.Session(ds.load_config(),0,start=p['routes'][cases[0]]['start'])
    db = s.navigator.database
    ds._attach_association_caches(db)
    goal, frame = ds.verified_associations(db, s.config['gsnav']['localization']['depth_alignment_weight'])
    for i in cases:
        t = p['routes'][i]
        events = []
        def query(rgb,K):
            return edge.recover(goal,db.atlas,s.navigator.map,rgb,K,events.append)
        lookup = _memoize(query,_image_key)
        for name,arm in p['profiles'].items():
            f = OUT/f'extra/{i:02d}/{name}.json'
            if not f.exists():
                cfg = ds.load_config()
                ds.improved.configure(cfg,arm)
                policy = ds._new_policy(cfg,cfg['local_policy']['checkpoint'])
                ds.bind(s,cfg,ds.DEFAULT)
                with patch.object(study.photo_stop,'PHOTO_RADIUS',.22):
                    r = study.prev.trial(s,cfg,policy,t,(lookup,frame),p['door'],'check')
                r.update(tags=tags, index=i, name=name, task_id=t['id'], recovery=events,
                         mode='edge',sensor_hz=cfg['rates']['sensor_hz'])
                ds.save(f,r)
            r = ds.read(f)
            base = ds.read(OUT/f'{i:02d}/{name}-recover.json')
            assert r['tags']==tags and r['task_id']==t['id'] and r['checkpoint_sha256']==p['weights'][name]
            assert r['goal_marker']==base['goal_marker'] and r['trace'][0]==base['trace'][0]
            assert len(r['recovery'])==2 and r['recovery'][0]['decision']=='no_fit'
            assert r['recovery'][1]['event']=='boundary_search'
            if r['photo_xy'] is not None:
                assert np.isclose(np.linalg.norm(np.subtract(r['photo_xy'],r['goal_marker'])),
                                  r['goal_localization_error_m'])
            print(i,name,r['recovery'][-1],r['goal_localization_error_m'],r['reason'],
                  r['actual_remaining_m'],r['contact'],r['fallen'],flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    run()
