"""Supplementary comparison with a photo threshold matching the 22 cm task radius."""
from contextlib import contextmanager
from unittest.mock import patch

from . import photo_stop


@contextmanager
def nominal(session, record):
    with patch.object(photo_stop,'PHOTO_RADIUS',.22),photo_stop.photo_stop(session,'check',record):
        yield


def run(indices):
    from pathlib import Path
    from . import photo_study as study
    ds=study.ds
    p=ds.read(study.LOCK)
    choice=ds.read(study.OUT/'selection.json')
    assert p['inputs']==study.inputs() and choice['protocol']==ds.digest(study.LOCK)
    assert choice['algorithm']==ds.digest(Path(photo_stop.__file__)) and choice['choice']=='check'
    tag=ds.digest(Path(__file__))
    todo=[]
    for i in indices:
        for name,arm in p['profiles'].items():
            dest=study.path_for(i,name,'nominal')
            if dest.exists():
                cache=ds.read(dest)
                assert cache['protocol']==choice['protocol'] and cache['supplement']==tag
            else:
                todo.append((i,name,arm,dest))
    if not todo:return
    cfg=ds.load_config()
    assert cfg==ds.params(cfg,ds.DEFAULT)
    assert ds.digest(Path(cfg['prepared'])/'navigation.npz')==ds.read(ds.OUT/'protocol.json')['physics']
    s=ds.Session(cfg,0,start=p['routes'][indices[0]]['start'])
    ds._attach_association_caches(s.navigator.database)
    verified=ds.verified_associations(s.navigator.database,cfg['gsnav']['localization']['depth_alignment_weight'])
    models={}
    for i,name,arm,dest in todo:
        t=p['routes'][i]
        if arm not in models:
            config=ds.load_config()
            ds.improved.configure(config,arm)
            models[arm]=(config,ds._new_policy(config,config['local_policy']['checkpoint']))
        config,policy=models[arm]
        ds.bind(s,config,ds.DEFAULT)
        with patch.object(photo_stop,'PHOTO_RADIUS',.22):
            r=study.trial(s,config,policy,t,verified,p['door'],'check')
        ref=ds.read(study.path_for(i,name,'base'))
        assert r['checkpoint_sha256']==p['weights'][name] and s.navigator.stopping_radius==.22
        for k in ('goal_marker','photo_xy','plan_xy','initial_localization_error_m'):
            assert r[k]==ref[k]
        assert r['trace'][0]==ref['trace'][0]
        r.update(mode='nominal',index=i,name=name,task_id=t['id'],sensor_hz=config['rates']['sensor_hz'],
                 protocol=choice['protocol'],algorithm=choice['algorithm'],supplement=tag)
        ds.save(dest,r)
        print(i,name,'nominal',int(r['door_clean']),int(r['clean']),int(r['contact']),r['reason'],
              round(r['actual_remaining_m'],3),round(r['tick_wall_s'],1),flush=True)


if __name__=='__main__':
    import argparse
    import cv2
    cv2.setNumThreads(1)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('indices',type=int,nargs='*')
    run(cli.parse_args().indices or list(range(15)))
