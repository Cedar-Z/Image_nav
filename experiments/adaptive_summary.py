"""Audit paired runs and export the adaptive study without loading CUDA."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import dist, isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/adaptive-study'
OLD = ROOT/'runs/exit-study'
LABEL = {'fixed':'固定 0.9 m', 'look':'仅自适应前视', 'full':'自适应前视和停车',
         'near50':'门前 0.5 m 加自适应停车', 'near70':'门前 0.7 m 加自适应停车'}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def audit():
    p = read(OUT/'protocol.json')
    tag = digest(OUT/'protocol.json')
    choice = read(OUT/'selection.json')
    assert choice['protocol']==tag and choice['choice']==max(choice['scores'],key=choice['scores'].get)
    assert len({t['id'] for t in p['routes']})==16
    assert p['success_m']==.22 and p['limit_s']==45.
    for path,expected in p['inputs'].items():
        actual = ROOT/path
        assert sha256(actual.read_bytes()).hexdigest()==expected or digest(actual)==expected, path
    for i,t in enumerate(p['routes']):
        dev = t['group']=='dev'
        modes = ['fixed',*p['options']] if dev else p['test']
        origin = None
        for name,hz in [('C',5),('D',10)]:
            for mode in modes:
                if dev and mode=='fixed':
                    j = t['source']
                    stage = 'dev' if j<5 else 'retain' if j<10 else 'test'
                    path = OLD/stage/f'{j:02d}'/(name+'-pair.json')
                    r = read(path)
                    assert r['protocol']==digest(OLD/'protocol.json')
                    assert r['algorithm']==p['inputs']['experiments/exit_fix.py']
                else:
                    path = OUT/f'{i:02d}'/f'{name}-{mode}.json'
                    r = read(path)
                    assert (r['protocol'],r['mode'],r['index'])==(tag,mode,i)
                    assert r['near']==(None if mode=='fixed' else p['options'][mode if dev else choice['choice']])
                assert (r['task_id'],r['name'],r['sensor_hz'])==(t['id'],name,hz)
                assert r['checkpoint_sha256']==p['weights'][name]
                assert r['goal_radius_m']==.22 and 0<=r['elapsed_s']<=45
                assert len(r['trace'])==1+r['control_steps']//3
                marker = r['trace'][0],r['goal_marker']
                if origin is None:
                    origin = marker
                assert origin==marker
                assert r['contact']==(r['contact_s'] is not None)
                stop = r['controller_status']=='reached'
                assert r['clean']==(stop and r['actual_remaining_m']<=.22 and not r['contact'] and not r['fallen'])
                false = r['reason']=='estimated_arrival_outside_goal'
                assert false==(stop and r['actual_remaining_m']>.22)
                when = r['exit_s']
                assert r['door_clean']==(when is not None and (r['contact_s'] is None or r['contact_s']>when)
                                         and not (r['fallen'] and r['elapsed_s']<=when))
                if mode=='fixed':
                    base = r
                shifts = [e for e in r['events'] if e['event']=='lookahead']
                brakes = [e for e in r['events'] if e['event']=='adaptive_radius']
                fixes = [e for e in r['events'] if e['event']=='exit_pose' and e['decision']=='corrected']
                assert len(brakes)==(len(fixes) if mode not in ('look','fixed') else 0)
                assert all(.16<=e['metres']<=.19 for e in brakes)
                assert all(e['metres']==(r['near'] if e['short'] else .9) for e in shifts)
                assert all(0<=e['sim_time_s']<=r['elapsed_s'] for e in shifts+brakes)
                if mode=='look':
                    look = r
                changed_motion = None
                if mode=='full':
                    changed_motion = r['trace']!=look['trace']
                    changed = next((e['sim_time_s'] for e in brakes if e['metres']<.19),None)
                    if changed is None:
                        assert r['trace']==look['trace'] and r['reason']==look['reason']
                    else:
                        # A different brake threshold cannot affect earlier motion.
                        count = int(changed*10+1.e-6)+1
                        assert len(look['trace'])>=count and look['trace'][:count]==r['trace'][:count]
                yield dict(group=t['group'],route=f"{t['test_seed']}/{t['case']}",profile=name,hz=hz,
                    mode=mode,door=None if t['group']=='open' else r['door_clean'],clean=r['clean'],
                    contact=r['contact'],fall=r['fallen'],false=false,timeout=r['reason']=='simulation_time_limit',
                    no_start=not r['control_steps'],reason=r['reason'],seconds=r['elapsed_s'],exit_s=when,
                    actual_cm=round(100*r['actual_remaining_m'],3),
                    goal_error_cm=None if r['goal_localization_error_m'] is None else round(100*r['goal_localization_error_m'],3),
                    estimated_cm=None if r['estimated_remaining_m'] is None else round(100*r['estimated_remaining_m'],3),
                    switched=bool(shifts),restored=any(not e['short'] for e in shifts),
                    fixes=len(fixes),adjusted=any(e['metres']<.19 for e in brakes),
                    brake_changed_trace=changed_motion,
                    last_radius_cm=round(100*brakes[-1]['metres'],3) if brakes else None,
                    gain=r['clean'] and not base['clean'],loss=base['clean'] and not r['clean'],
                    seconds_saved=round(base['elapsed_s']-r['elapsed_s'],3) if base['clean'] and r['clean'] else None,
                    identical=r['trace']==base['trace'] and r['status']==base['status'] and r['reason']==base['reason'],
                    source=path.relative_to(ROOT).as_posix())


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for profile in (r['profile'],'both'):
            groups[(r['group'],profile,r['mode'])].append(r)
    for (group,profile,mode),rs in groups.items():
        keys = ['clean','contact','fall','false','timeout','no_start','switched','restored','adjusted','gain','loss','identical']
        stats = {k:sum(r[k] for r in rs) for k in keys}
        matched = [r for r in rs if r['clean'] and not r['gain']]
        yield dict(group=group,profile=profile,mode=mode,n=len(rs),
                   door=None if group=='open' else sum(r['door'] for r in rs),**stats,
                   median_final_cm=median(r['actual_cm'] for r in rs),
                   kept_successes=len(matched),
                   median_saved_s=round(median(r['seconds_saved'] for r in matched),3) if matched else None)


def correction_errors(rows):
    """Ground truth is used only after evaluation, at the matching time sample."""
    for row in rows:
        run = read(ROOT/row['source'])
        for e in run['events']:
            if e['event']!='exit_pose' or e['decision']!='corrected':
                continue
            t = e['sim_time_s']
            index = round(t*10)
            assert isclose(index/10,t,abs_tol=1.e-7)
            truth = 100*dist(run['trace'][index][:2],run['goal_marker'])
            before = abs(e['before_cm']-truth)
            after = abs(e['after_cm']-truth)
            yield dict(group=row['group'],route=row['route'],profile=row['profile'],mode=row['mode'],
                       time_s=index/10,actual_cm=round(truth,3),before_cm=e['before_cm'],after_cm=e['after_cm'],
                       error_before_cm=round(before,3),error_after_cm=round(after,3),
                       error_change_cm=round(after-before,3),source=row['source'])


def export():
    rows = list(audit())
    assert len(rows)==96 and len({r['source'] for r in rows})==96
    stats = list(summarize(rows))
    for f,records in [('trials',rows),('summary',stats),('corrections',list(correction_errors(rows)))]:
        with (OUT/(f+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            w = csv.DictWriter(stream,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    for x in stats:
        if x['group']=='door' or x['profile']=='both':
            print(*(x[k] for k in ('group','profile','mode','n','door','clean','contact','fall','false','timeout',
                                   'no_start','switched','restored','adjusted','gain','loss','identical')))


if __name__=='__main__':
    export()
