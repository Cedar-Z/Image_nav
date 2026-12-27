"""Audit the start study, including both settling and subsequent physics contacts."""
import csv
from hashlib import sha256
import json
from math import dist, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/start-study'
LOCK = OUT/'protocol.json'


def read(f):
    return json.loads(f.read_bytes())


def digest(f):
    return sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def collect(extra=False):
    p = read(LOCK)
    assert len(p['routes'])==len({r['id'] for r in p['routes']})==12
    assert (p['success_m'],p['limit_s'],p['startup_accuracy_m'])==(.22,45.,.10)
    for f,tag in p['inputs'].items():
        source=ROOT/f
        assert sha256(source.read_bytes()).hexdigest()==tag or digest(source)==tag,f
    rows=[]
    for i,t in enumerate(p['routes']):
        ref={}
        for name,hz in [('C',5),('D',10)]:
            modes = ['base','safe']
            if extra:
                if t['group']=='contact' or t.get('origin')==7:
                    modes.append('clearance')
                modes.extend(['checked','confirmed'])
            for mode in modes:
                f=OUT/f'{i:02d}'/f'{name}-{mode}.json'
                if mode in ('checked','clearance','confirmed'):
                    f=OUT/mode/f'{i:02d}'/f'{name}.json'
                r=read(f)
                if mode=='clearance':
                    assert r['algorithm']==digest(ROOT/'experiments/start_clearance.py')
                if mode in ('checked','confirmed'):
                    assert r['algorithm']==digest(ROOT/'experiments/start_ready.py')
                    assert r['clearance']==digest(ROOT/'experiments/start_clearance.py')
                    if mode=='checked':
                        assert r['runner']==digest(ROOT/'experiments/start_checked_trial.py')
                        checked=r
                    else:
                        assert r['runner']==digest(ROOT/'experiments/start_final.py')
                        assert r['confirmation']==digest(ROOT/'experiments/start_confirm.py')
                        if not any(e.get('decision')=='no_verified_pose' for e in checked['startup']):
                            assert checked['trace']==r['trace'] and checked['reason']==r['reason'],f
                events={e['event']:e for e in r['startup']}
                start=events.get('spawn',{})
                view=events.get('start_view',{})
                depth=events.get('start_depth',{})
                assert (r['mode'],r['name'],r['sensor_hz'],r['index'])==(mode,name,hz,i)
                assert r['protocol']==digest(LOCK) and r['task_id']==t['id']
                assert r['checkpoint_sha256']==p['weights'][name] and r['goal_radius_m']==.22
                assert r['requested']==t['start'] and r['settled_pose']==r['trace'][0]
                assert len(r['trace'])==1+r['control_steps']//3 and 0<=r['elapsed_s']<=45
                assert isclose(r['actual_remaining_m'],dist(r['final_xy'], r['goal_marker']))
                assert r['clean']==(r['controller_status']=='reached' and r['actual_remaining_m']<=.22
                                    and not r['contact'] and not r['fallen'])
                hit=r['first_live_contact']
                assert r['contact']==(r['settled_contact'] or hit is not None)
                if mode=='base':
                    base=r
                    assert not r['startup']
                else:
                    assert start['event']=='spawn'
                    assert start['original_contact']==base['settled_contact']
                    assert start['final_contact']==r['settled_contact']
                    blocked=start['blocked'] or view.get('blocked',False)
                    assert blocked==(r['failure_stage']=='spawn')
                    if not blocked:
                        assert r['photo_xy']==base['photo_xy']
                assert r['goal_marker']==base['goal_marker']
                yaw=view.get('yaw_deg') or start.get('yaw_deg',0)
                if not yaw:
                    assert r['settled_pose']==base['settled_pose']
                else:
                    assert (base['settled_contact'] or view.get('coverage',1)<.15) and 0<abs(yaw)<=180
                if name=='C':
                    ref[mode]=r
                else:
                    for key in ('settled_pose','settled_contact','goal_marker','photo_xy'):
                        assert r[key]==ref[mode][key],(i,mode,key)
                retry=next((e for e in r['startup'] if e['event']=='start_fit'),None)
                if retry and retry['decision']=='accepted':
                    assert retry['support']>=.80 and retry['loss']<=1.5
                same=base['trace']==r['trace'] and base['reason']==r['reason']
                if not yaw and not retry and not start.get('blocked') and depth.get('decision','keep')=='keep' and not view.get('blocked'):
                    assert same,(i,name)
                err=r['initial_localization_error_m']
                started=bool(r['control_steps'])
                assert not started or err is not None
                if name=='D':
                    assert err==ref[mode]['initial_localization_error_m']
                rows.append(dict(group=t['group'],index=i,route=f"{t['test_seed']}/{t['case']}",
                    mode=mode,model=name,hz=hz,requested_contact=base['settled_contact'],
                    settled_contact=r['settled_contact'],yaw_delta_deg=yaw,
                    settled_shift_cm=round(100*dist(r['settled_pose'][:2],base['settled_pose'][:2]),4),
                    blocked=bool(start.get('blocked') or view.get('blocked')),matched=r['photo_xy'] is not None,
                    goal_error_cm=None if r['goal_localization_error_m'] is None else round(100*r['goal_localization_error_m'],4),
                    confirmation=events.get('start_confirmation',{}).get('decision'),
                    depth_check=depth.get('decision'),original_depth=view.get('coverage'),new_depth=view.get('after'),
                    retry=bool(retry),fit=(retry or {}).get('decision'),extra_s=(retry or {}).get('wall_s'),
                    initial_error_cm=None if err is None else round(100*err,4),
                    within10=err is not None and err<=.10,started=started,clean=r['clean'],
                    initial_failure=r['failure_stage']=='initial_association',
                    false_stop=r['reason']=='estimated_arrival_outside_goal',
                    timeout=r['reason']=='simulation_time_limit',contact=r['contact'],live_contact=hit is not None,
                    first_live_s=None if hit is None else round(hit['time_s'],4),fallen=r['fallen'],
                    gain=r['clean'] and not base['clean'],lost=base['clean'] and not r['clean'],
                    identical=same,stage=r['failure_stage'],reason=r['reason'],elapsed_s=r['elapsed_s'],
                    final_cm=round(100*r['actual_remaining_m'],3) if started else None,source=f.relative_to(ROOT).as_posix()))
    assert len(rows)==len({x['source'] for x in rows})==(106 if extra else 48)
    return rows


def stats(rows):
    counts=('requested_contact','settled_contact','blocked','matched','retry','initial_failure','started',
            'within10','clean','false_stop','timeout','contact','live_contact','fallen','gain','lost','identical')
    for group in ('all','known','control','contact','near','fresh','spawn'):
        for hz in (5,10):
            for mode in ('base','safe','clearance','checked','confirmed'):
                rs=[x for x in rows if x['hz']==hz and x['mode']==mode and
                    (group=='all' or x['group']==group or (group=='fresh' and x['group'] in ('contact','near')) or (group=='spawn' and x['requested_contact']))]
                if not rs or (mode=='clearance' and group!='spawn'):
                    continue
                yield dict(group=group,hz=hz,mode=mode,n=len(rs),**{k:sum(x[k] for x in rs) for k in counts})


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--extra',action='store_true')
    extra=parser.parse_args().extra
    rows=collect(extra)
    prefix='all_' if extra else ''
    summary=list(stats(rows))
    for name,data in [('trials',rows),('summary',summary)]:
        with (OUT/(prefix+name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(*summary[0])
    for row in summary:
        if row['group'] in ('all','fresh'):
            print(*row.values())
