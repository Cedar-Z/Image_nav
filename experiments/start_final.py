"""Replay all twelve routes with the final cross-check enabled."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch
import cv2

from go2_gs_image_nav.experiments import start_study as study, start_ready, start_clearance, start_confirm
from evaluate import _image_key, _memoize

OUT = study.OUT/'confirmed'
ds = study.ds


def run(indices):
    p = ds.read(study.LOCK)
    assert p['inputs']==study.inputs()
    tags = dict(protocol=ds.digest(study.LOCK), confirmation=ds.digest(Path(start_confirm.__file__)), algorithm=ds.digest(Path(start_ready.__file__)),
                clearance=ds.digest(Path(start_clearance.__file__)), runner=ds.digest(Path(__file__)))
    cfg = ds.load_config()
    s = ds.Session(cfg,0,start=p['routes'][indices[0]]['start'])
    db = s.navigator.database
    ds._attach_association_caches(db)
    goal,frame = ds.verified_associations(db,cfg['gsnav']['localization']['depth_alignment_weight'])
    models = {}
    for i in indices:
        t = p['routes'][i]
        events = []
        def lookup(rgb,K):
            return study.goal_edge.recover(goal,db.atlas,s.navigator.map,rgb,K,events.append)
        cached = _memoize(lookup,_image_key)
        for name,arm in p['profiles'].items():
            f = OUT/f'{i:02d}'/f'{name}.json'
            if not f.exists():
                if arm not in models:
                    config = ds.load_config()
                    ds.improved.configure(config,arm)
                    models[arm] = config,ds._new_policy(config,config['local_policy']['checkpoint'])
                config,policy = models[arm]
                ds.bind(s,config,ds.DEFAULT)
                with patch.object(study.startup,'Startup',partial(start_confirm.Confirmed,session=s)):
                    r = study.trial(s,config,policy,t,(cached,frame),p['door'],'safe')
                r.update(tags,mode='confirmed',index=i,name=name,task_id=t['id'],
                         sensor_hz=config['rates']['sensor_hz'],goal_events=events)
                ds.save(f,r)
            r = ds.read(f)
            assert all(r[k]==v for k,v in tags.items()) and r['checkpoint_sha256']==p['weights'][name]
            print(i,name,[x.get('decision',x.get('yaw_deg')) for x in r['startup']],
                  r['initial_localization_error_m'],r['reason'],r['actual_remaining_m'],r['contact'],flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('indices',type=int,nargs='*')
    run(cli.parse_args().indices or list(range(12)))
