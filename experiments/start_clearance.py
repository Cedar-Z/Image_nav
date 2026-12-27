"""Supplementary spawn study. Test walking space before committing to a heading."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from go2_gs_image_nav.geometry import wrap
from go2_gs_image_nav.gsnav.safety import ActionShield
from go2_gs_image_nav.experiments import start_study as study
from evaluate import _image_key, _memoize

ds = study.ds
OUT = study.OUT/'clearance'


def can_step(shield, base):
    direction = np.array([np.cos(base[2]),np.sin(base[2]),0.])
    return all(shield.pose_clear(base+d*direction,shield.footprint) for d in np.linspace(0.,.1,5))


def heading(plant,shield):
    original = plant.start.copy()
    valid = []
    try:
        for deg in range(-180,180,5):
            q = original.copy()
            q[2] = wrap(q[2]+np.deg2rad(deg))
            # Reject obvious overlaps early. All finalists must also pass the
            # real settling test and a new sweep at the resulting body pose.
            if not shield.pose_clear(q,shield.footprint):
                continue
            plant.initialise(q)
            if not plant.contact and not plant.fallen and can_step(shield,plant.xyyaw):
                valid.append(deg)
        # Prefer the center of a wide connected angular interval. Break ties
        # by the smallest turn from the requested yaw.
        def margin(deg):
            for d in range(5,181,5):
                if any((deg+k+180)%360-180 not in valid for k in (d,-d)):
                    return d-5
            return 180
        if not valid:
            plant.initialise(original)
            return None
        selected = max(valid,key=lambda a:(margin(a),-abs(a)))
        q = original.copy()
        q[2] = wrap(q[2]+np.deg2rad(selected))
        plant.initialise(q)
        assert not plant.contact and not plant.fallen and can_step(shield,plant.xyyaw)
        return selected
    finally:
        plant.start = original


class Clearance(study.startup.Startup):
    def __init__(self,record,*,shield):
        super().__init__(record)
        self.shield = shield

    def settle(self,plant):
        if not plant.contact or plant.fallen:
            return super().settle(plant)
        yaw = heading(plant,self.shield)
        if yaw is None:
            self.record(dict(event='clearance',decision='fallback'))
            return super().settle(plant)
        self.blocked = False
        self.record(dict(event='spawn',original_contact=True,final_contact=False,yaw_deg=yaw,blocked=False))
        self.record(dict(event='clearance',decision='clear'))


def run(indices):
    p=ds.read(study.LOCK)
    assert p['inputs']==study.inputs()
    tags=dict(protocol=ds.digest(study.LOCK),algorithm=ds.digest(Path(__file__)))
    cfg=ds.load_config()
    s=ds.Session(cfg,0,start=p['routes'][indices[0]]['start'])
    db=s.navigator.database
    ds._attach_association_caches(db)
    goal,frame=ds.verified_associations(db,cfg['gsnav']['localization']['depth_alignment_weight'])
    for i in indices:
        t=p['routes'][i]
        assert t['group']=='contact' or t.get('origin')==7
        events=[]
        def lookup(rgb,K):
            return study.goal_edge.recover(goal,db.atlas,s.navigator.map,rgb,K,events.append)
        cached=_memoize(lookup,_image_key)
        for name,arm in p['profiles'].items():
            f=OUT/f'{i:02d}'/f'{name}.json'
            if not f.exists():
                config=ds.load_config()
                ds.improved.configure(config,arm)
                policy=ds._new_policy(config,config['local_policy']['checkpoint'])
                ds.bind(s,config,ds.DEFAULT)
                shield=ActionShield(s.navigator.map,config['robot'],config['gsnav']['safety'])
                with patch.object(study.startup,'Startup',partial(Clearance,shield=shield)):
                    r=study.trial(s,config,policy,t,(cached,frame),p['door'],'safe')
                r.update(tags,mode='clearance',index=i,name=name,task_id=t['id'],
                         sensor_hz=config['rates']['sensor_hz'],goal_events=events)
                ds.save(f,r)
            r=ds.read(f)
            assert all(r[k]==v for k,v in tags.items()) and r['checkpoint_sha256']==p['weights'][name]
            print(i,name,r['startup'][:2],r['initial_localization_error_m'],r['reason'],
                  r['actual_remaining_m'],r['contact'],flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('indices',type=int,nargs='*')
    run(cli.parse_args().indices or [2,5,6,7,8])
