"""Check every fresh run and export a complete, sortable table for the door study."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

from door_plan import OUT, read, screens

HIST = OUT.parent/'ab-task-comparison'
NAMES = dict(original='A',same_weights='B',improved_5='C',improved_10='D')


def stats(rows):
    return dict(n=len(rows), pass_clean=sum(r['door_clean'] for r in rows) if rows[0]['split']!='regression' else None,
                reached_clean=sum(r['clean'] for r in rows), contact=sum(r['contact'] for r in rows),
                falls=sum(r['fallen'] for r in rows), false_stop=sum(r['reason']=='estimated_arrival_outside_goal' for r in rows),
                timeout=sum(r['reason']=='simulation_time_limit' for r in rows),
                no_start=sum(r['control_steps']==0 for r in rows),
                median_final_cm=round(median(r['actual_remaining_m']*100 for r in rows),2))


def clean(row):
    return (row['controller_status']=='reached' and row['actual_remaining_m']<=.22
            and not row['contact'] and not row['fallen'] and row['elapsed_s']<=45.)


def main():
    p=read(OUT/'protocol.json')
    fingerprint=sha256((OUT/'protocol.json').read_bytes()).hexdigest()
    meta=read(HIST/'protocol.json')
    assert meta['hashes']['bundled']==p['original']
    old={(r['task_id'],NAMES[r['variant']]):r for r in
         map(json.loads,(HIST/'paired.jsonl').read_text(encoding='utf8').splitlines())}
    assert len(old)==48 and len({t['id'] for t in p['routes']})==22
    origin={}
    runs=[]
    for stage in ('screen','mix','paired','check','confirm','regression'):
        plan=read(OUT/(stage+'.json')) if stage!='screen' else dict(indices=list(range(4)),specs=screens(p))
        for i in plan['indices']:
            t=p['routes'][i]
            for name,spec in plan['specs'].items():
                r=read(OUT/stage/f'{i:02d}'/(name+'.json'))
                assert (r['name'],r['index'],r['plan'],r['task_id'],r['spec'],r['protocol'])==(name,i,stage,t['id'],spec,fingerprint)
                assert r['values']=={**p['defaults'],**spec.get('values',{})}
                arm=spec.get('model','bundled')
                policy={'bundled':'bundled','5hz':'5hz-4frames','10hz':'10hz-7frames'}[arm]
                assert r['checkpoint_sha256']==meta['hashes'][policy]
                assert r['sensor_hz']==(10 if arm=='10hz' else 5)
                assert r['clean']==clean(r) and r['goal_radius_m']==.22 and r['elapsed_s']<=45.
                assert r['contact']==(r['contact_s'] is not None)
                assert origin.setdefault(i,(r['goal_marker'],r['trace'][0]))==(r['goal_marker'],r['trace'][0])
                if stage=='check':
                    ref=old[(t['id'],name)]
                    for key in ('status','contact','reason','fallen','elapsed_s','checkpoint_sha256'):
                        assert ref[key]==r[key],(key,name)
                    assert isclose(ref['actual_remaining_m'],r['actual_remaining_m'],abs_tol=1.e-6)
                    continue
                r.update(split=t['split'],source='new')
                runs.append(r)
    for i,t in enumerate(p['routes'][10:],10):
        for name in NAMES.values():
            r=old[t['id'],name]
            assert r['goal_marker']==origin[i][0] and r['goal_radius_m']==.22
            assert r['start']==t['start'] and r['goal']==t['goal']
            assert r['checkpoint_sha256']==meta['hashes'][r['arm']]
            r.update(name=name,index=i,plan='regression',split='regression',source='old',
                     sensor_hz=10 if name=='D' else 5,clean=clean(r),values=p['defaults'])
            runs.append(r)
    groups=defaultdict(list)
    with (OUT/'trials.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['阶段','版本或参数','路线','频率Hz','无接触穿过窄口','全程无接触到达','碰撞','跌倒','误停','超时','未启动',
                    '剩余cm','仿真秒','首次接触秒','穿过秒','前视m','更新m','路径权重','转向权重','地图余量m','记录来源','权重SHA256'])
        for r in runs:
            t=p['routes'][r['index']]
            narrow=r['split']!='regression'
            groups[r['plan'],r['name']].append(r)
            w.writerow([r['plan'],r['name'],f"{t['test_seed']}/{t['case']}",r['sensor_hz'],
                        int(r['door_clean']) if narrow else '',int(r['clean']),int(r['contact']),int(r['fallen']),
                        int(r['reason']=='estimated_arrival_outside_goal'),int(r['reason']=='simulation_time_limit'),
                        int(r['control_steps']==0),round(100*r['actual_remaining_m'],3) if r['control_steps'] else '',
                        round(r['elapsed_s'],3),r.get('contact_s'),r.get('exit_s') if narrow else '',
                        *(r['values'][k] for k in p['defaults']),r['source'],r['checkpoint_sha256']])
    out={}
    for (stage,name),rs in groups.items():
        out.setdefault(stage,{})[name]=stats(rs)
    (OUT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Records',len(runs),'historical',len(old),'plus 4 repeat checks')
    for stage in ['confirm','regression']:
        for name,m in out[stage].items():
            print(stage,name,*list(m.values()))


if __name__=='__main__':
    main()
