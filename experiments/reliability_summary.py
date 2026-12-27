"""Paired, event-level and trial-level audit for native depth verification."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import dist, isclose, remainder, tau
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/reliability-study'
LOCK=OUT/'protocol.json'
CHOICE=OUT/'selection.json'
ALGO=ROOT/'experiments/reliable_pose.py'


def digest(path):
    return sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify_inputs(p):
    assert p['success_m']==.22 and p['limit_s']==45 and len(p['routes'])==17
    for path,tag in p['inputs'].items():
        source=ROOT/path
        assert sha256(source.read_bytes()).hexdigest()==tag or digest(source)==tag,path


def trial(p,i,name,mode):
    path=OUT/f'{i:02d}'/f'{name}-{mode}.json'
    t=p['routes'][i]
    r=read(path)
    assert (r['name'],r['mode'],r['index'],r['task_id'])==(name,mode,i,t['id'])
    assert r['protocol']==digest(LOCK) and r['algorithm']==(None if mode=='base' else digest(ALGO))
    assert r['sensor_hz']==(5 if name=='C' else 10) and r['checkpoint_sha256']==p['weights'][name]
    assert r['goal_radius_m']==.22 and 0<=r['elapsed_s']<=45 and len(r['trace'])==1+r['control_steps']//3
    assert r['contact']==(r['contact_s'] is not None)
    reached=r['controller_status']=='reached'
    assert r['clean']==(reached and r['actual_remaining_m']<=.22 and not r['contact'] and not r['fallen'])
    assert (r['reason']=='estimated_arrival_outside_goal')==(reached and r['actual_remaining_m']>.22)
    assert r['door_clean']==(r['exit_s'] is not None and (not r['contact'] or r['contact_s']>r['exit_s'])
                             and not (r['fallen'] and r['elapsed_s']<=r['exit_s']))
    common=dict(group=t['group'],index=i,route=f"{t['test_seed']}/{t['case']}",stack=t['stack'],
                profile=name,hz=r['sensor_hz'],mode=mode)
    events=r['events']
    checks=[e for e in events if e['event']=='depth_check']
    measures=[e for e in events if e['event']=='measurement']
    poses=[e for e in events if e['event']=='exit_pose']
    assert len(measures)==sum(e['event']=='exit_fit' for e in events)<=6
    assert [e['decision'] for e in measures if e['decision']!='pending']==[e['decision'] for e in poses]
    assert len(poses)<=3 and (not checks if mode=='base' else len(checks)<=len(measures))
    corrections=[]
    for e in measures:
        k=round(e['sim_time_s']*10)
        assert isclose(k/10,e['sim_time_s'],abs_tol=1.e-7)
        assert dist(e['truth'][:2],r['trace'][k][:2])<1.e-6
        if e['decision']!='corrected':
            assert e['before']==e['after']
            continue
        before,after=[100*dist(e[key][:2],e['truth'][:2]) for key in ('before','after')]
        yaw=[abs(remainder(e[key][2]-e['truth'][2],tau)) for key in ('before','after')]
        corrections.append(dict(common,time_s=k/10,before_cm=round(before,4),after_cm=round(after,4),
             change_cm=round(after-before,4),yaw_before_rad=round(yaw[0],5),yaw_after_rad=round(yaw[1],5),
             improved=after<before,helpful=before-after>1.,harmful=after-before>5.))
    assert len(corrections)==sum(e['decision']=='corrected' for e in poses)
    est=r['estimated_remaining_m']
    actual=r['actual_remaining_m']
    row=dict(common,clean=r['clean'],door=r['door_clean'],contact=r['contact'],fall=r['fallen'],
             false_stop=r['reason']=='estimated_arrival_outside_goal',timeout=r['reason']=='simulation_time_limit',
             no_start=not r['control_steps'],reason=r['reason'],elapsed_s=r['elapsed_s'],actual_cm=round(100*actual,3),
             estimated_cm=None if est is None else round(100*est,3),
             final_distance_error_cm=None if est is None else round(100*abs(est-actual),3),
             attempts=len(poses),frames=len(measures),checks=len(checks),
             rejected=sum(e['decision']!='verified' for e in checks),
             refined=sum(e['decision']=='verified' and e.get('refined',False) for e in checks),
             extra_s=round(sum(e['wall_s'] for e in checks),4),
             fixes=len(corrections),updated=bool(corrections),improved=sum(e['improved'] for e in corrections),
             helpful=sum(e['helpful'] for e in corrections),harmful=sum(e['harmful'] for e in corrections),
             worse=sum(e['change_cm']>0 for e in corrections),source=path.relative_to(ROOT).as_posix())
    return row,corrections,(r['trace'][0],r['goal_marker'],r['initial_localization_error_m'],r['goal_localization_error_m'])


def gather(p,group,methods):
    rows,events=[],[]
    for i,t in enumerate(p['routes']):
        if t['group']!=group:continue
        for name in p['profiles']:
            for mode in ['base',*methods]:
                r,changes,origin=trial(p,i,name,mode)
                if mode=='base':
                    base,marker=r,origin
                assert marker==origin,(i,name,mode)
                r.update(gain=r['clean'] and not base['clean'],lost=base['clean'] and not r['clean'],
                         new_unsafe=(r['contact'] or r['fall']) and not (base['contact'] or base['fall']))
                rows.append(r)
                events.extend(changes)
    return rows,events


def score(rows):
    c=Counter()
    for r in rows:
        for k in ('new_unsafe','clean','false_stop','harmful','helpful','worse'):
            c[k]+=r[k]
    return [-c['new_unsafe'],c['clean'],-c['false_stop'],-c['harmful'],c['helpful'],-c['worse'],
            int(rows[0]['mode']=='audit')]


def select(p):
    rows,_=gather(p,'dev',p['methods'])
    scores={mode:score([r for r in rows if r['mode']==mode]) for mode in p['methods']}
    selected=max(scores,key=scores.get)
    value=dict(protocol=digest(LOCK),algorithm=digest(ALGO),scores=scores,choice=selected,
               ranking=p['ranking'],selector=digest(Path(__file__)))
    if CHOICE.exists():
        assert read(CHOICE)==value
    else:
        CHOICE.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
    print('Development only',scores,selected)
    return selected


def stats(rows,events):
    groups=defaultdict(list)
    for r in rows:
        for profile in (r['profile'],'both'):
            groups[r['group'],profile,r['mode']].append(r)
    for (group,profile,mode),rs in groups.items():
        ev=[e for e in events if e['group']==group and e['mode']==mode and profile in ('both',e['profile'])]
        values={k:sum(r[k] for r in rs) for k in ('door','clean','false_stop','timeout','no_start','contact',
                   'fall','gain','lost','new_unsafe','frames','checks','rejected','refined','attempts','fixes',
                   'updated','improved','helpful','harmful','worse')}
        assert values['fixes']==len(ev)
        def med(data):
            nums=[v for v in data if v is not None]
            return round(median(nums),3) if nums else None
        yield dict(group=group,profile=profile,mode=mode,n=len(rs),**values,
             before_cm=med(e['before_cm'] for e in ev),after_cm=med(e['after_cm'] for e in ev),
             yaw_after_rad=med(e['yaw_after_rad'] for e in ev),
             final_distance_error_cm=med(r['final_distance_error_cm'] for r in rs),
             terminal_cm=med(r['actual_cm'] for r in rs),extra_wall_s=round(sum(r['extra_s'] for r in rs),3))


def export(p,choice):
    rows,events=gather(p,'dev',p['methods'])
    tests,fixes=gather(p,'test',[choice])
    rows.extend(tests)
    events.extend(fixes)
    assert len(rows)==86==len(set(r['source'] for r in rows))
    summary=list(stats(rows,events))
    for key,data in [('trials',rows),('corrections',events),('summary',summary)]:
        with (OUT/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    for s in summary:
        print(*(s[k] for k in ('group','profile','mode','n','door','clean','false_stop','timeout','contact',
                                'fixes','updated','improved','helpful','harmful','worse','before_cm','after_cm',
                                'final_distance_error_cm','extra_wall_s')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--export',action='store_true')
    args=cli.parse_args()
    plan=read(LOCK)
    verify_inputs(plan)
    chosen=select(plan)
    if args.export:export(plan,chosen)
