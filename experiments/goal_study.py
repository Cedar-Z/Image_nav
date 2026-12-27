"""Compare failure-only goal recovery on the previous eight routes and eight new ones."""
import argparse
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from go2_gs_image_nav.experiments import photo_study as prev, goal_recovery as recovery, photo_stop
from evaluate import _memoize, _image_key

ds = prev.ds
OUT = ds.ROOT/'runs/goal-study'
LOCK = OUT/'protocol.json'


def inputs():
    return {**prev.inputs(), **{str(f.relative_to(ds.ROOT)): ds.digest(f) for f in (
        prev.LOCK, Path(recovery.__file__), Path(photo_stop.__file__), Path(__file__).resolve(),
        ds.ROOT/'gsnav/atlas.py', ds.ROOT/'experiments/frame_rate/trial_localization.py')}}


def prepare():
    old = ds.read(prev.LOCK)
    assert prev.inputs() == old['inputs']
    scene = ds.Scene(ds.load_config())
    m = scene.map
    routes = [dict(old['routes'][i], group='previous', source_index=i) for i in range(5, 13)]
    seen = ds.read(ds.STUDY/'held_out_routes.json')
    for f in [prev.LOCK, prev.prior.LOCK, prev.prior.prior.LOCK, prev.es.LOCK,
              prev.es.ps.LOCK, ds.OUT/'protocol.json']:
        seen.extend(ds.read(f)['routes'])
    for split in ('train', 'validation'):
        seen.extend(e['task'] for e in ds.read(ds.ROOT/'assets/gsnav/training'/split/'manifest.json')['episodes'])
    blocked = {ds._route_cells(m, t) for t in seen}
    for seed in range(1200101, 2200101, 1000):
        for case, t in enumerate(scene.tasks(seed, 8)):
            a, b = t['start'][1], t['goal'][1]
            if (a>b) != bool(len(routes)%2) or min(a,b)>=-1.78 or max(a,b)<=-.69:
                continue
            cells = ds._route_cells(m, t)
            if cells in blocked or min(m.clearance[c] for c in cells)<.36:
                continue
            photo = (prev.pose(*t['goal'])@scene.mount)[:2, 3]
            gap = float(np.linalg.norm(photo-m.nearest(photo)))
            if not .05 <= gap <= .205:
                continue
            path = scene.planner.path(t['start'][:2], t['goal'][:2])
            if abs(path[np.argmin(abs(path[:,1]+1.3)),0]+10.825)>=.15:
                continue
            if prev.es.ps.passage.passage_axis(m, path) is None:
                continue
            blocked.add(cells)
            routes.append(dict(t, group='fresh', test_seed=seed, case=case, map_offset_m=gap))
            if len(routes)==16:
                break
        if len(routes)==16:
            break
    assert len(routes)==16 and len({t['id'] for t in routes})==16
    ds.save(LOCK, dict(routes=routes, inputs=inputs(), door=old['door'], profiles=old['profiles'],
                       weights=old['weights'], limit_s=45., success_m=.22, goal_error_limit_m=.10))
    print([(t['test_seed'],t['case']) for t in routes])


def run(indices):
    p = ds.read(LOCK)
    assert p['inputs']==inputs()
    cfg = ds.load_config()
    assert cfg==ds.params(cfg, ds.DEFAULT)
    assert ds.digest(Path(cfg['prepared'])/'navigation.npz')==ds.read(ds.OUT/'protocol.json')['physics']
    s = ds.Session(cfg, 0, start=p['routes'][indices[0]]['start'])
    db = s.navigator.database
    ds._attach_association_caches(db)
    goal, frame = ds.verified_associations(db, cfg['gsnav']['localization']['depth_alignment_weight'])
    models = {}
    for i in indices:
        t = p['routes'][i]
        events = []
        def retry(rgb, K):
            return recovery.recover(goal, db.atlas, s.navigator.map, rgb, K, events.append)
        cached = _memoize(retry, _image_key)
        for mode in ('base', 'recover'):
            for name, arm in p['profiles'].items():
                f = OUT/f'{i:02d}'/f'{name}-{mode}.json'
                if f.exists():
                    saved = ds.read(f)
                    assert saved['protocol']==ds.digest(LOCK) and saved['task_id']==t['id']
                    continue
                if arm not in models:
                    config = ds.load_config()
                    ds.improved.configure(config, arm)
                    models[arm] = config, ds._new_policy(config, config['local_policy']['checkpoint'])
                config, policy = models[arm]
                ds.bind(s, config, ds.DEFAULT)
                with patch.object(photo_stop, 'PHOTO_RADIUS', .22):
                    r = prev.trial(s, config, policy, t, (goal if mode=='base' else cached, frame),
                                   p['door'], 'check')
                assert policy.sha256==p['weights'][name]
                r.update(index=i, mode=mode, name=name, task_id=t['id'], protocol=ds.digest(LOCK),
                         sensor_hz=config['rates']['sensor_hz'], recovery=list(events) if mode=='recover' else [])
                if mode=='base' and t['group']=='previous':
                    ref = ds.read(prev.path_for(t['source_index'],name,'nominal'))
                    for k in ('goal_marker','trace','reason','clean','contact','fallen','photo_xy'):
                        assert r[k]==ref[k], (i,name,k)
                ds.save(f, r)
                print(i, name, mode, r['goal_localization_error_m'], r['failure_stage'], r['reason'],
                      round(r['actual_remaining_m'],3), r['contact'], flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command', choices=('prepare','run'))
    cli.add_argument('indices', type=int, nargs='*')
    args = cli.parse_args()
    if args.command=='prepare':
        prepare()
    else:
        run(args.indices or list(range(16)))
