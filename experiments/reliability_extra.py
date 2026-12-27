"""Supplementary test of the other method. The primary selection remains fixed."""
import argparse
from pathlib import Path

import cv2

from go2_gs_image_nav.experiments import reliability_study as study, reliable_pose

ds=study.ds


def run(indices):
    p=ds.read(study.LOCK)
    selection=ds.read(study.OUT/'selection.json')
    assert p['inputs']==study.inputs() and selection['protocol']==ds.digest(study.LOCK)
    assert selection['algorithm']==ds.digest(Path(reliable_pose.__file__))
    mode, = [m for m in p['methods'] if m!=selection['choice']]
    assert indices and all(p['routes'][i]['group']=='test' for i in indices)
    cfg=ds.load_config()
    assert cfg==ds.params(cfg,ds.DEFAULT)
    assert ds.digest(Path(cfg['prepared'])/'navigation.npz')==ds.read(ds.OUT/'protocol.json')['physics']
    s=ds.Session(cfg,0,start=p['routes'][indices[0]]['start'])
    ds._attach_association_caches(s.navigator.database)
    verified=ds.verified_associations(s.navigator.database,cfg['gsnav']['localization']['depth_alignment_weight'])
    models={}
    for i in indices:
        t=p['routes'][i]
        for name,arm in p['profiles'].items():
            f=study.dest(i,name,mode)
            if f.exists():
                row=ds.read(f)
                assert row['protocol']==selection['protocol'] and row['algorithm']==selection['algorithm']
                continue
            if arm not in models:
                config=ds.load_config()
                ds.improved.configure(config,arm)
                models[arm]=(config,ds._new_policy(config,config['local_policy']['checkpoint']))
            config,policy=models[arm]
            ds.bind(s,config,ds.DEFAULT)
            row=study.trial(s,config,policy,t,verified,p['door'],mode,i,name)
            ref=ds.read(study.dest(i,name,'base'))
            assert row['trace'][0]==ref['trace'][0] and row['goal_marker']==ref['goal_marker']
            assert row['checkpoint_sha256']==p['weights'][name] and s.navigator.stopping_radius==.22
            row.update(mode=mode,index=i,name=name,task_id=t['id'],sensor_hz=config['rates']['sensor_hz'],
                       protocol=selection['protocol'],algorithm=selection['algorithm'],secondary=True)
            ds.save(f,row)
            print(i,name,mode,row['status'],row['reason'],round(row['actual_remaining_m'],3),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('indices',type=int,nargs='*')
    args=cli.parse_args()
    run(args.indices or [i for i,t in enumerate(ds.read(study.LOCK)['routes']) if t['group']=='test'])
