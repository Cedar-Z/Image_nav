"""Validate all paired startup and navigation results before reporting counts."""
import csv
from hashlib import sha256
import json
from math import dist, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/goal-study'
LOCK = OUT/'protocol.json'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def collect():
    p = read(LOCK)
    assert len(p['routes'])==16 and len({t['id'] for t in p['routes']})==16
    assert p['goal_error_limit_m']==.10 and p['success_m']==.22 and p['limit_s']==45.
    for f, key in p['inputs'].items():
        path = ROOT/f
        assert sha256(path.read_bytes()).hexdigest()==key or digest(path)==key, f
    rows = []
    for i, t in enumerate(p['routes']):
        assert t['group']==('previous' if i<8 else 'fresh')
        for name, hz in [('C',5), ('D',10)]:
            base = None
            for mode in ('base','recover'):
                path = OUT/f'{i:02d}'/f'{name}-{mode}.json'
                r = read(path)
                assert (r['index'],r['task_id'],r['mode'],r['name'])==(i,t['id'],mode,name)
                assert r['protocol']==digest(LOCK) and r['checkpoint_sha256']==p['weights'][name]
                assert r['sensor_hz']==hz and r['goal_radius_m']==p['success_m']
                assert 0<=r['elapsed_s']<=45 and len(r['trace'])==1+r['control_steps']//3
                started = r['control_steps']>0
                goal = r['goal_localization_error_m']
                assert (goal is None)==(r['photo_xy'] is None)
                assert not started or goal is not None
                if goal is not None:
                    assert isclose(goal, dist(r['photo_xy'], r['goal_marker']))
                actual = r['actual_remaining_m']
                assert isclose(actual, dist(r['final_xy'], r['goal_marker']))
                reached = r['controller_status']=='reached'
                assert r['clean']==(reached and actual<=.22 and not r['contact'] and not r['fallen'])
                if started:
                    assert r['contact']==(r['contact_s'] is not None)
                if mode=='base':
                    base = r
                    assert not r['recovery']
                assert base['trace'][0]==r['trace'][0] and base['goal_marker']==r['goal_marker']
                same = base['trace']==r['trace'] and base['reason']==r['reason']
                assert len(r['recovery'])<=1
                ev = r['recovery'][0] if r['recovery'] else {}
                if ev:
                    assert mode=='recover' and base['failure_stage']=='goal_association'
                    assert ev['original']==base['reason']
                    assert (ev['decision']=='accepted')==(goal is not None)
                    if goal is not None:
                        assert ev['scores'][0]<.018 and ev['detail_corr']>=.30
                else:
                    assert same and r['photo_xy']==base['photo_xy'], path
                rows.append(dict(group=t['group'], index=i, route=f"{t['test_seed']}/{t['case']}",
                     model=name, hz=hz, mode=mode, matched=goal is not None,
                     within10=goal is not None and goal<=.10, over10=goal is not None and goal>.10,
                     goal_cm=round(goal*100,4) if goal is not None else None, started=started,
                     door=r['door_clean'], clean=r['clean'], false_stop=reached and actual>.22,
                     timeout=r['reason']=='simulation_time_limit', contact=r['contact'],
                     moving_contact=r['contact_s'] is not None, fall=r['fallen'],
                     elapsed_s=r['elapsed_s'], final_cm=round(actual*100,3) if started else None,
                     stage=r['failure_stage'], reason=r['reason'], identical=same,
                     retry=bool(ev), choice=ev.get('decision'), detail_corr=ev.get('detail_corr'),
                     best_mae=(ev.get('scores') or [None])[0], extra_s=ev.get('wall_s'),
                     source=path.relative_to(ROOT).as_posix()))
    assert len(rows)==64==len({r['source'] for r in rows})
    for i in range(16):
        for mode in ('base','recover'):
            a,b = [x for x in rows if x['index']==i and x['mode']==mode]
            assert a['goal_cm']==b['goal_cm'] and a['choice']==b['choice']
    return rows


def stats(rows):
    keys = ('matched','within10','over10','started','door','clean','false_stop','timeout',
            'contact','moving_contact','fall','retry','identical')
    for group in ('previous','fresh'):
        for hz in (5,10):
            for mode in ('base','recover'):
                rs = [r for r in rows if (r['group'],r['hz'],r['mode'])==(group,hz,mode)]
                assert len(rs)==8
                yield dict(group=group, hz=hz, mode=mode, n=len(rs),
                           **{k:sum(x[k] for x in rs) for k in keys})


def supplement(rows):
    folder = OUT/'extra'
    tags = read(folder/'protocol.json')
    indices = tags.pop('indices')
    assert tags['protocol']==digest(LOCK)
    assert tags['algorithm']==digest(ROOT/'experiments/goal_edge.py')
    assert tags['runner']==digest(ROOT/'experiments/goal_extra.py')
    assert tags['atlas']==sha256((OUT/'edge.npz').read_bytes()).hexdigest()
    assert set(indices)=={x['index'] for x in rows if x['choice']=='no_fit'}
    result = []
    for x in rows:
        if x['mode']!='recover' or x['index'] not in indices:
            continue
        f = folder/f"{x['index']:02d}"/(x['model']+'.json')
        r, old = read(f), read(ROOT/x['source'])
        assert r['tags']==tags and r['trace'][0]==old['trace'][0]
        for key in ('goal_marker','index','name','task_id','sensor_hz','checkpoint_sha256','goal_radius_m'):
            assert r[key]==old[key]
        e = r['recovery'][-1]
        goal, actual = r['goal_localization_error_m'], r['actual_remaining_m']
        assert (e['decision']=='accepted')==(goal is not None)
        if goal is not None:
            assert isclose(goal,dist(r['goal_marker'],r['photo_xy']))
        assert isclose(actual,dist(r['goal_marker'],r['final_xy']))
        reached = r['controller_status']=='reached'
        assert r['clean']==(reached and actual<=.22 and not r['contact'] and not r['fallen'])
        started = r['control_steps']>0
        result.append(dict(x, group='extra', mode='edge', matched=goal is not None,
            goal_cm=round(goal*100,4) if goal is not None else None, within10=goal is not None and goal<=.10,
            over10=goal is not None and goal>.10, started=started, door=r['door_clean'], clean=r['clean'],
            false_stop=reached and actual>.22, timeout=r['reason']=='simulation_time_limit',
            contact=r['contact'], moving_contact=r['contact_s'] is not None, fall=r['fallen'],
            elapsed_s=r['elapsed_s'], final_cm=round(actual*100,3) if started else None,
            stage=r['failure_stage'], reason=r['reason'], identical=r['trace']==old['trace'] and r['reason']==old['reason'],
            choice=e['decision'], detail_corr=e['detail_corr'], best_mae=(e['scores'] or [None])[0],
            extra_s=sum(event['wall_s'] for event in r['recovery']),source=f.relative_to(ROOT).as_posix()))
    assert len(result)==2*len(indices)
    return result


if __name__=='__main__':
    rows = collect()
    summary = list(stats(rows))
    exports = [('trials',rows), ('summary',summary)]
    if (OUT/'extra/protocol.json').exists():
        exports.append(('extra_trials',supplement(rows)))
    for name, data in exports:
        with (OUT/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    for row in summary:
        print(*row.values())
