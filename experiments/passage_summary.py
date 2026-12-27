"""Rank on the previous routes only. Verify and compare fresh paired runs."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


OUT=Path(__file__).resolve().parents[1]/'runs/passage-study'
OLD=OUT.parent/'door-study'
PROTOCOL=OUT/'protocol.json'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def score(rows):
    return [sum(r['door_clean'] for r in rows),sum(r['clean'] for r in rows),
            -sum(r['contact'] or r['fallen'] for r in rows),
            -sum(r['reason']=='estimated_arrival_outside_goal' for r in rows)]


def counts(rows):
    passed,arrived,hits,errors=score(rows)
    return dict(n=len(rows),passed=passed,arrived=arrived,contact=sum(r['contact'] for r in rows),
                fallen=sum(r['fallen'] for r in rows),false_stop=-errors,
                timeout=sum(r['reason']=='simulation_time_limit' for r in rows),
                no_start=sum(r['control_steps']==0 for r in rows))


def load(stage, i, name, mode, p):
    task=p['routes'][i]
    if stage=='old':
        r=read(OLD/'confirm'/f'{i+4:02d}'/(name+'.json'))
        assert r['index']==i+4 and r['protocol']==digest(OLD/'protocol.json')
        assert r['spec'].get('rules') and 'values' not in r['spec']
    else:
        r=read(OUT/stage/f'{i:02d}'/f'{name}-{mode}.json')
        assert r['index']==i and r['mode']==mode and r['stage']==stage and r['protocol']==digest(PROTOCOL)
    assert r['name']==name and r['sensor_hz']==(10 if name=='D' else 5)
    assert r['task_id']==task['id'] and r['elapsed_s']<=45. and r['goal_radius_m']==.22
    assert r['contact']==(r['contact_s'] is not None)
    assert isclose(r['control_steps']/30,r['elapsed_s'])
    cross,ex,hit=r['cross_s'],r['exit_s'],r['contact_s']
    assert ex is None or (cross is not None and 0<=cross<=ex<=r['elapsed_s'])
    assert r['door_clean']==(ex is not None and (hit is None or hit>ex) and
                               not (r['fallen'] and r['elapsed_s']<=ex))
    assert r['clean']==(r['controller_status']=='reached' and r['actual_remaining_m']<=.22 and
                         not (r['contact'] or r['fallen']))
    ref=read(OLD/'confirm/04'/(name+'.json'))
    assert r['checkpoint_sha256']==ref['checkpoint_sha256']
    return r


def collect(p, split, variants):
    rows=[]
    for i in p[split]:
        seen=None
        for mode,stage in variants.items():
            for name in p['profiles']:
                r=load(stage,i,name,mode,p)
                origin=r['trace'][0],r['goal_marker']
                if seen is None:
                    seen=origin
                assert origin==seen
                t=p['routes'][i]
                rows.append(dict(**{k:r[k] for k in ('name','sensor_hz','checkpoint_sha256','door_clean',
                    'clean','contact','fallen','reason','control_steps','elapsed_s','contact_s','exit_s',
                    'actual_remaining_m','estimated_remaining_m')},stage=stage,split=split,mode=mode,
                    active=sum(e['active'] for e in r['events'] if e['event']=='alignment'),
                    route=f"{t['test_seed']}/{t['case']}",
                    direction='向上' if t['start'][1]<p['door']['center'][1] else '向下'))
    return rows


def groups(rows):
    out=defaultdict(list)
    for r in rows:
        out[r['split'],r['mode'],r['name']].append(r)
    totals={}
    for (split,mode,name),rs in out.items():
        data=counts(rs)
        print(split,mode,name,*data.values())
        by_dir={s:counts([r for r in rs if r['direction']==s]) for s in ('向上','向下')}
        totals.setdefault(split,{}).setdefault(mode,{})[name]=dict(**data,directions=by_dir)
    return totals


def main(export):
    p=read(PROTOCOL)
    assert len(p['routes'])==len({t['id'] for t in p['routes']})==12
    rows=collect(p,'development',{'base':'old',**{m:'dev' for m in p['settings']}})
    ranking={m:score([r for r in rows if r['mode']==m]) for m in ('base',*p['settings'])}
    chosen=max(p['settings'],key=ranking.get)
    choice=dict(protocol=digest(PROTOCOL),setting=chosen,metrics=p['score'],ranking=ranking)
    target=OUT/'selection.json'
    if target.exists():
        assert read(target)==choice
    else:
        target.write_text(json.dumps(choice,indent=2)+'\n',encoding='utf8')
    print('Selection',chosen,ranking)
    if not export:
        groups(rows)
        return
    rows.extend(collect(p,'confirmation',{'base':'base',chosen:'test'}))
    assert len(rows)==90
    # No duplicate task, policy and alignment setting within a split.
    assert len({(r['route'],r['name'],r['mode']) for r in rows})==90
    stats=groups(rows)
    (OUT/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    with (OUT/'trials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['分组','路线','方向','版本','频率Hz','方法','无接触过门','全程无接触到达','碰撞','跌倒',
                    '误停','超时','未启动','实际终距cm','估计终距cm','仿真秒','首次接触秒','过门秒','对正生效帧数','来源','权重SHA256'])
        for r in rows:
            cm=lambda v: round(100*v,3) if r['control_steps'] and v is not None else ''
            w.writerow(['开发' if r['split']=='development' else '独立复测',r['route'],r['direction'],r['name'],
                        r['sensor_hz'],r['mode'],int(r['door_clean']),int(r['clean']),int(r['contact']),int(r['fallen']),
                        int(r['reason']=='estimated_arrival_outside_goal'),int(r['reason']=='simulation_time_limit'),
                        int(r['control_steps']==0),cm(r['actual_remaining_m']),cm(r['estimated_remaining_m']),
                        r['elapsed_s'],r['contact_s'],r['exit_s'],r['active'],r['stage'],r['checkpoint_sha256']])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true')
    main(parser.parse_args().export)
