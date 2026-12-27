"""Audit the three frozen arms and the separate 22 cm sensitivity experiment."""
import csv
from math import dist, isclose
from pathlib import Path

import photo_summary as primary

OUT=primary.OUT
SUPPLEMENT=Path(__file__).with_name('photo_radius.py')


def nominal(p,i,name,ref,base):
    f=OUT/f'{i:02d}'/f'{name}-nominal.json'
    r=primary.read(f)
    assert r['mode']=='nominal' and r['protocol']==primary.digest(primary.LOCK)
    assert r['algorithm']==primary.digest(primary.ALGO) and r['supplement']==primary.digest(SUPPLEMENT)
    for key in ('task_id','index','name','sensor_hz','checkpoint_sha256','goal_marker','photo_xy','plan_xy',
                'initial_localization_error_m','goal_radius_m'):
        assert r[key]==ref[key],(i,name,key)
    assert 0<=r['elapsed_s']<=p['limit_s'] and len(r['trace'])==1+r['control_steps']//3
    assert isclose(r['actual_remaining_m'],dist(r['final_xy'],r['goal_marker']))
    assert r['trace'][0]==ref['trace'][0]
    started=bool(r['control_steps'])
    if started:
        assert r['contact']==(r['contact_s'] is not None)
        assert isclose(r['estimated_remaining_m'],dist(r['tracked_xy'],r['plan_xy']))
    reached=r['controller_status']=='reached'
    assert r['clean']==(reached and r['actual_remaining_m']<=.22 and not r['contact'] and not r['fallen'])
    assert (r['reason']=='estimated_arrival_outside_goal')==(reached and r['actual_remaining_m']>.22)
    assert r['door_clean']==(r['exit_s'] is not None and (r['contact_s'] is None or r['contact_s']>r['exit_s'])
                             and not (r['fallen'] and r['elapsed_s']<=r['exit_s']))
    events=[e for e in r['events'] if e['event']=='photo_stop']
    defer=next((e for e in events if e['decision']=='defer'),None)
    assert len(r['brakes'])<=1 and (not reached or r['brakes'])
    brake=r['brakes'][0]['position'] if r['brakes'] else None
    if not base['offset_cm']:
        assert not events
    elif brake is not None:
        assert events[-1]['decision']=='brake' and events[-1]['photo_m']<=.22
        assert isclose(events[-1]['photo_m'],dist(brake[:2],r['photo_xy']))
    same=r['trace']==ref['trace'] and r['reason']==ref['reason']
    if defer is None:
        assert same,(i,name)
    else:
        assert ref['brakes'] and isclose(defer['sim_time_s'],ref['brakes'][0]['time_s'])
        k=int(defer['sim_time_s']*10+1.e-7)+1
        assert r['trace'][:k]==ref['trace'][:k]
    cm=primary.cm
    x=dict(base,mode='nominal',tracked_error_cm=cm(r['tracked_xy'],r['final_xy']),
           clean=r['clean'],door=r['door_clean'],false_stop=r['reason']=='estimated_arrival_outside_goal',
           timeout=r['reason']=='simulation_time_limit',no_start=not started,reason=r['reason'],
           contact=r['contact'],motion_contact=r['contact_s'] is not None,fall=r['fallen'],
           elapsed_s=r['elapsed_s'],deferred=defer is not None,
           first_defer_s=None if defer is None else defer['sim_time_s'],
           defer_photo_cm=None if defer is None else round(100*defer['photo_m'],4),
           brake_plan_cm=cm(brake,r['plan_xy']),brake_photo_cm=cm(brake,r['photo_xy']),
           plan_cm=cm(r['tracked_xy'],r['plan_xy']),photo_cm=cm(r['tracked_xy'],r['photo_xy']),
           actual_cm=cm(r['final_xy'],r['goal_marker']),source=f.relative_to(primary.ROOT).as_posix(),
           gain=r['clean'] and not base['clean'],lost=base['clean'] and not r['clean'],
           new_unsafe=(r['contact'] or r['fallen']) and not (base['contact'] or base['fall']),
           identical=same,saved_cm=round(base['actual_cm']-cm(r['final_xy'],r['goal_marker']),4))
    return x


def all_rows():
    p=primary.read(primary.LOCK)
    primary.verify_inputs(p)
    choice=primary.read(primary.CHOICE)
    assert choice['protocol']==primary.digest(primary.LOCK) and choice['algorithm']==primary.digest(primary.ALGO)
    assert choice['choice']=='check' and choice['selector']==primary.digest(Path(primary.__file__))
    rows=[]
    for g in ('dev','test','control'):
        rows.extend(primary.gather(p,g,p['methods'] if g=='dev' else ['check']))
    for i,t in enumerate(p['routes']):
        for name in p['profiles']:
            ref,base=primary.trial(p,i,name,'base')
            rows.append(nominal(p,i,name,ref,base))
    assert len(rows)==100==len({x['source'] for x in rows})
    for r in rows:
        r['role']={'base':'baseline','nominal':'supplementary'}.get(r['mode'],
                     'selection' if r['group']=='dev' else 'primary')
    return rows


def export():
    rows=all_rows()
    summary=list(primary.stats(rows))
    for key,records in [('all_trials',rows),('all_summary',summary)]:
        with (OUT/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    for r in summary:
        if r['profile']=='both' or r['group']=='test':
            print(*(r[k] for k in ('group','profile','mode','n','clean','false_stop','timeout','no_start',
                'motion_contact','fall','deferred','after_defer_success','after_defer_false','median_saved_cm')))


if __name__=='__main__':
    export()
