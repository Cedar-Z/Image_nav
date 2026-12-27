"""Export the exact preset photos and independently check the recovery search."""
import argparse
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from go2_gs_image_nav.experiments import goal_study as study
from evaluate import _select_preset_goal

ds, recovery = study.ds, study.recovery
OUT = study.OUT


def probe(s, rgb, K, stem, folder, edge=False):
    a = s.navigator.database.atlas
    start = perf_counter()
    if edge:
        from go2_gs_image_nav.experiments.goal_edge import search
        matches = search(a, s.navigator.map, rgb, K)
        n, k = None, 8
    else:
        matches, n, k = recovery.search(a, s.navigator.map, rgb, K)
    ok, reason, corr = recovery.verify(a, s.navigator.map, rgb, K, matches)
    result = dict(decision=reason, correlation=corr, coarse=n, refined=k, wall_s=perf_counter()-start)
    if matches:
        transform = matches[0].T_navigation_camera
        result.update(xy=transform[:2,3].tolist(), best_mae=matches[0].photometric_mae)
        if ok:
            render = a.renderer.render(transform, K, rgb.shape[1], rgb.shape[0])
            Image.fromarray(render.rgb).save(folder/f'{stem}-fit.png')
    print(stem, result, flush=True)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--audit', action='store_true')
    cli.add_argument('--edge', action='store_true', help='audit the separate boundary runs')
    args = cli.parse_args()
    cv2.setNumThreads(1)
    p = ds.read(study.LOCK)
    assert p['inputs']==study.inputs()
    s = ds.Session(ds.load_config(), 0, start=p['routes'][0]['start'])
    folder = OUT/'images'
    folder.mkdir(exist_ok=True)
    for i, task in enumerate(p['routes']):
        _select_preset_goal(s, task)
        stem = f'{i:02d}'
        Image.fromarray(s.goal_rgb).save(folder/f'{stem}.png')
        if args.audit or args.edge:
            if args.edge:
                if i not in ds.read(OUT/'extra/protocol.json')['indices']:
                    continue
                run = ds.read(OUT/'extra'/stem/'C.json')
                stem = 'edge-'+stem
            else:
                run = ds.read(OUT/stem/'C-recover.json')
            if not run['recovery'] or (folder/f'{stem}.json').exists():
                continue
            result = probe(s, s.goal_rgb, s.goal_K, stem, folder, args.edge)
            assert result['decision']==run['recovery'][-1]['decision']
            if result['decision']=='accepted':
                assert np.allclose(result['xy'], run['photo_xy'], atol=1.e-5, rtol=0.)
            ds.save(folder/f'{stem}.json', result)
    # Directly challenge the fallback, bypassing the initial matcher.
    h,w = s.goal_rgb.shape[:2]
    patterns = {'flat':np.full((h,w,3), 120, dtype=np.uint8),
                'noise':np.random.default_rng(71).integers(0,256,(h,w,3),dtype=np.uint8),
                'stripes':np.repeat((((np.indices((h,w))[1]//20)%2)*120+60).astype(np.uint8)[:,:,None],3,2)}
    for name, rgb in patterns.items():
        if args.edge:
            name = 'edge-'+name
        if not (folder/f'{name}.json').exists():
            result = probe(s, rgb, s.goal_K, name, folder, args.edge)
            ds.save(folder/f'{name}.json', result)


if __name__=='__main__':
    main()
