"""Validate and summarize projected-goal pairs without importing the simulator."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import dist, isclose
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/photo-study'
LOCK=OUT/'protocol.json'
CHOICE=OUT/'selection.json'
ALGO=ROOT/'experiments/photo_stop.py'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def verify_inputs(p):
    assert p['success_m']==.22 and p['limit_s']==45 and len(p['routes'])==15
    assert len({t['id'] for t in p['routes']})==15
    for path,tag in p['inputs'].items():
        source=ROOT/path
        assert sha256(source.read_bytes()).hexdigest()==tag or digest(source)==tag,path


def cm(a,b):
    return None if a is None or b is None else round(100*dist(a[:2],b[:2]),4)


def trial(p,i,name,mode):
    path=OUT/f'{i:02d}'/f'{name}-{mode}.json'
    t=p['routes'][i]
    r=read(path)
    assert (r['name'],r['mode'],r['index'],r['task_id'])==(name,mode,i,t['id'])
    assert r['protocol']==digest(LOCK) and r['algorithm']==(None if mode=='base' else digest(ALGO))
    assert r['sensor_hz']==(5 if name=='C' else 10) and r['checkpoint_sha256']==p['weights'][name]
    assert r['goal_radius_m']==.22 and 0<=r['elapsed_s']<=45 and len(r['trace'])==1+r['control_steps']//3
    assert isclose(r['actual_remaining_m'],dist(r['final_xy'],r['goal_marker']))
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
    gap=cm(r['photo_xy'],r['plan_xy'])
    assert len(r['brakes'])<=1 and (not reached or r['brakes'])
    brake=r['brakes'][0]['position'] if r['brakes'] else None
    if mode=='base' or not gap:
        assert not events
    elif brake is not None:
        assert events[-1]['decision']=='brake' and events[-1]['photo_m']<=.19
        assert isclose(events[-1]['photo_m'],dist(brake[:2],r['photo_xy']))
    defer=next((e for e in events if e['decision']=='defer'),None)
    row=dict(group=t['group'],index=i,route=f"{t['test_seed']}/{t['case']}",profile=name,
        hz=r['sensor_hz'],mode=mode,map_offset_cm=round(100*t['map_offset_m'],4),
        offset_cm=gap,photo_error_cm=cm(r['photo_xy'],r['goal_marker']),
        tracked_error_cm=cm(r['tracked_xy'],r['final_xy']),clean=r['clean'],door=r['door_clean'],
        false_stop=r['reason']=='estimated_arrival_outside_goal',timeout=r['reason']=='simulation_time_limit',
        no_start=not started,reason=r['reason'],contact=r['contact'],motion_contact=r['contact_s'] is not None,
        fall=r['fallen'],elapsed_s=r['elapsed_s'],deferred=defer is not None,
        first_defer_s=None if defer is None else defer['sim_time_s'],
        defer_photo_cm=None if defer is None else round(100*defer['photo_m'],4),
        brake_plan_cm=cm(brake,r['plan_xy']),brake_photo_cm=cm(brake,r['photo_xy']),
        plan_cm=cm(r['tracked_xy'],r['plan_xy']),photo_cm=cm(r['tracked_xy'],r['photo_xy']),
        actual_cm=cm(r['final_xy'],r['goal_marker']),source=path.relative_to(ROOT).as_posix())
    return r,row


def gather(p,group,methods):
    rows=[]
    for i,t in enumerate(p['routes']):
        if t['group']!=group:continue
        for name in p['profiles']:
            for m in ['base',*methods]:
                r,x=trial(p,i,name,m)
                if m=='base':
                    base,r0=x,r
                for key in ('goal_marker','photo_xy','plan_xy','initial_localization_error_m','checkpoint_sha256'):
                    assert r[key]==r0[key]
                assert r['trace'][0]==r0['trace'][0]
                same=r['trace']==r0['trace'] and r['reason']==r0['reason']
                if x['deferred']:
                    # Before the first veto, both controllers have the same observations and trajectory.
                    assert r0['brakes'] and isclose(x['first_defer_s'],r0['brakes'][0]['time_s'])
                    k=int(x['first_defer_s']*10+1.e-7)+1
                    assert r['trace'][:k]==r0['trace'][:k]
                else:
                    assert same,(i,name,m)
                x.update(gain=x['clean'] and not base['clean'],lost=base['clean'] and not x['clean'],
                    new_unsafe=(x['contact'] or x['fall']) and not (base['contact'] or base['fall']),
                    identical=same,saved_cm=round(base['actual_cm']-x['actual_cm'],4))
                rows.append(x)
    return rows


def stats(rows):
    groups=defaultdict(list)
    for r in rows:
        for profile in (r['profile'],'both'):
            groups[r['group'],profile,r['mode']].append(r)
    for (g,profile,m),rs in groups.items():
        counts={k:sum(r[k] for r in rs) for k in ('door','clean','false_stop','timeout','no_start',
              'contact','motion_contact','fall','gain','lost','new_unsafe','identical','deferred')}
        active=[r for r in rs if r['deferred']]
        yield dict(group=g,profile=profile,mode=m,n=len(rs),**counts,
               after_defer_success=sum(r['clean'] for r in active),
               after_defer_timeout=sum(r['timeout'] for r in active),
               after_defer_false=sum(r['false_stop'] for r in active),
               median_saved_cm=round(median(r['saved_cm'] for r in active),3) if active else None)


def select(p):
    rows=gather(p,'dev',p['methods'])
    scores={s['mode']:[-s['new_unsafe'],s['clean'],-s['false_stop'],-s['timeout'],-s['lost'],
                        int(s['mode']=='check')] for s in stats(rows)
            if s['profile']=='both' and s['mode']!='base'}
    selected=max(scores,key=scores.get)
    choice=dict(protocol=digest(LOCK),algorithm=digest(ALGO),scores=scores,choice=selected,
                ranking=p['ranking'],selector=digest(Path(__file__)))
    if CHOICE.exists():
        assert read(CHOICE)==choice
    else:
        CHOICE.write_text(json.dumps(choice,indent=2)+'\n',encoding='utf8')
    print('Development',scores,selected)
    return selected


def export(p,choice):
    rows=gather(p,'dev',p['methods'])
    for group in ('test','control'):
        rows.extend(gather(p,group,[choice]))
    assert len(rows)==70==len({r['source'] for r in rows})
    summary=list(stats(rows))
    for key,data in [('trials',rows),('summary',summary)]:
        with (OUT/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    for s in summary:
        print(*(s[k] for k in ('group','profile','mode','n','door','clean','false_stop','timeout','no_start',
                 'contact','motion_contact','fall','gain','lost','deferred','after_defer_success','median_saved_cm')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--export',action='store_true')
    args=cli.parse_args()
    plan=read(LOCK)
    verify_inputs(plan)
    chosen=select(plan)
    if args.export:export(plan,chosen)
