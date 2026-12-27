"""Offline diagnostic: identify projected goals only when the logged distances force a unique grid cell."""
import csv

import numpy as np

from go2_gs_image_nav.experiments import reliability_summary as study
from go2_gs_image_nav.navigation_map import NavigationMap


def projection(grid, run):
    goal=np.asarray(run['goal_marker'])
    localized_error=run['goal_localization_error_m']
    if localized_error is None:
        return None
    points=grid.world(np.argwhere(grid.free))
    poses={e['sim_time_s']:e for e in run['events'] if e['event']=='exit_pose'}
    minimum=0.
    n=0
    # Distances are logged to 0.001 cm. Allow half a unit plus rounding noise.
    epsilon=0.00000501
    for e in run['events']:
        if e['event']!='measurement' or e['decision']!='corrected':
            continue
        for key in ('before','after'):
            xy=np.array(e[key][:2])
            radius=poses[e['sim_time_s']][key+'_cm']/100
            minimum=max(minimum,abs(np.linalg.norm(goal-xy)-radius)-epsilon)
            points=points[np.abs(np.linalg.norm(points-xy,axis=1)-radius)<=epsilon]
            n+=1
    # If a raw photo estimate could produce all the distances, a projection
    # cannot be attributed confidently. Do not infer an offset in that case.
    if minimum<=localized_error or len(points)!=1:
        return None
    target=points[0]
    return dict(constraints=n,photo_error_cm=100*localized_error,offset_cm=100*np.linalg.norm(target-goal),
                photo_x=goal[0],photo_y=goal[1],target_x=target[0],target_y=target[1])


def main():
    p=study.read(study.LOCK)
    study.verify_inputs(p)
    grid=NavigationMap.load(study.ROOT/'assets/test2_corridor/navigation.npz')
    rows=[]
    for i,t in enumerate(p['routes']):
        if t['group']!='test':
            continue
        for name in p['profiles']:
            for mode in ('base',*p['methods']):
                r,_,_=study.trial(p,i,name,mode)
                out=projection(grid,study.read(study.ROOT/r['source']))
                if out:
                    rows.append(dict(route=r['route'],profile=name,mode=mode,**out))
    with (study.OUT/'projections.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=['route','profile','mode','constraints','photo_error_cm',
                                         'offset_cm','photo_x','photo_y','target_x','target_y'])
        w.writeheader()
        w.writerows(rows)
    print('Uniquely identified',[(r['route'],r['profile'],r['mode'],round(r['offset_cm'],2)) for r in rows])


if __name__=='__main__':
    main()
