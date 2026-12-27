"""Select a post-passage fix on development routes, then audit paired trials."""
from collections import defaultdict
import argparse
import csv
from hashlib import sha256
import json
from math import dist, isclose
from pathlib import Path
from statistics import median

OUT=Path(__file__).resolve().parents[1]/'runs/exit-study'
PRIOR=OUT.parent/'passage-study'
LOCK=OUT/'protocol.json'


def read(f):
    return json.loads(f.read_text(encoding='utf-8'))


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def locked(f,data):
    if f.exists():
        if read(f)!=data:
            raise ValueError('Inconsistent study inputs or data at '+str(f))
    else:
        f.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def load(p,stage,i,name,mode):
    t=p['routes'][i]
    if stage=='old':
        source,index=t['previous']
        f=PRIOR/source/f'{index:02d}'/(name+('.json' if source=='regression' else '-steer.json'))
        r=read(f)
        assert r['mode']=='steer' and r['protocol']==p['prior']
    else:
        f=OUT/stage/f'{i:02d}'/f'{name}-{mode}.json'
        r=read(f)
        assert r['stage']==stage and r['index']==i and r['mode']==mode and r['protocol']==digest(LOCK)
        assert r['sensor_hz']==(10 if name=='D' else 5)
        expected=digest(OUT.parents[1]/'experiments/exit_fix.py') if mode!='base' else None
        assert r['algorithm']==expected
    assert r['name']==name and r['task_id']==t['id']
    assert r['checkpoint_sha256']==read(PRIOR/'dev/00'/(name+'-steer.json'))['checkpoint_sha256']
    assert r['goal_radius_m']==.22 and r['elapsed_s']<=45.
    assert r['contact']==(r['contact_s'] is not None)
    assert isclose(r['control_steps']/30,r['elapsed_s']) and len(r['trace'])==1+r['control_steps']//3
    passed,hit,cross=r['exit_s'],r['contact_s'],r['cross_s']
    assert passed is None or (cross is not None and 0<=cross<=passed<=r['elapsed_s'])
    assert r['door_clean']==(passed is not None and (hit is None or hit>passed)
                             and not (r['fallen'] and r['elapsed_s']<=passed))
    assert r['clean']==(r['controller_status']=='reached' and r['actual_remaining_m']<=.22
                        and not r['contact'] and not r['fallen'])
    fixes=[e for e in r['events'] if e['event']=='exit_pose' and e['decision']=='corrected']
    fits=[e for e in r['events'] if e['event']=='exit_fit']
    assert len(fixes)<=3 and 2*len(fixes)<=len(fits)<=6
    return dict(r,fixes=len(fixes),fits=len(fits),fit_wall_s=sum(e['wall_s'] for e in fits),
                first_fix_s=fixes[0]['sim_time_s'] if fixes else None,
                false_stop=r['reason']=='estimated_arrival_outside_goal',
                timeout=r['reason']=='simulation_time_limit',no_start=r['control_steps']==0,
                source=stage,mode=mode,route=f"{t['test_seed']}/{t['case']}",
                direction='向上' if t['start'][1]<p['door']['center'][1] else '向下')


def gather(p,split,modes):
    group=[]
    stage={'development':'dev','retention':'retain','test':'test'}[split]
    for i in p[split]:
        origin=None
        for name in p['profiles']:
            ref=load(p,'base' if split=='test' else 'old',i,name,'base')
            for r in [ref]+[load(p,stage,i,name,mode) for mode in modes]:
                pose=r['trace'][0],r['goal_marker']
                if origin is None:origin=pose
                assert origin==pose
                r['split']=split
                r['new_hit']=bool((r['contact'] or r['fallen']) and not (ref['contact'] or ref['fallen']))
                r['gain']=r['clean'] and not ref['clean']
                r['loss']=ref['clean'] and not r['clean']
                group.append(r)
    return group


def stats(rs):
    cols=['door_clean','clean','contact','fallen','false_stop','timeout','no_start','gain','loss','new_hit','fits','fixes']
    return dict(n=len(rs),**{k:sum(r[k] for r in rs) for k in cols},
                corrected_runs=sum(r['fixes']>0 for r in rs),
                fit_wall_s=round(sum(r['fit_wall_s'] for r in rs),3))


def rank(rs):
    s=stats(rs)
    return [-s['new_hit'],s['clean'],-s['false_stop'],-s['timeout'],s['door_clean'],-s['fits']]


def accuracy(rows,chosen):
    """Offline only. Compare both estimates against the same pre-action pose."""
    by_split=defaultdict(list)
    with (OUT/'corrections.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['分组','路线','版本','方案','仿真秒','校正前估计cm','校正后估计cm','该时刻实际cm',
                    '校正前绝对误差cm','校正后绝对误差cm','误差减小'])
        for r in rows:
            if r['mode']!=chosen:
                continue
            for e in r['events']:
                if e['event']!='exit_pose' or e['decision']!='corrected':
                    continue
                t=e['sim_time_s']
                i=round(t*10)
                assert isclose(t,i/10,abs_tol=1e-8)
                actual=100*dist(r['trace'][i][:2],r['goal_marker'])
                a,b=e['before_cm'],e['after_cm']
                before,after=abs(a-actual),abs(b-actual)
                by_split[r['split']].append((before,after))
                w.writerow([r['split'],r['route'],r['name'],chosen,round(t,3),a,b,round(actual,3),
                            round(before,3),round(after,3),int(after<before)])
    return {s:dict(n=len(x),median_before_cm=round(median(a for a,b in x),3),
                   median_after_cm=round(median(b for a,b in x),3),improved=sum(b<a for a,b in x))
            for s,x in by_split.items()}


def main(export):
    p=read(LOCK)
    assert len(p['routes'])==len({t['id'] for t in p['routes']})==16
    assert p['prior']==digest(PRIOR/'protocol.json')
    dev=gather(p,'development',p['methods'])
    ranks={m:rank([r for r in dev if r['mode']==m]) for m in p['methods']}
    chosen=max(ranks,key=ranks.get)
    locked(OUT/'selection.json',dict(protocol=digest(LOCK),algorithm=digest(OUT.parents[1]/'experiments/exit_fix.py'),
            setting=chosen,criteria=p['ranking'],scores=ranks))
    print('Selected',chosen,ranks)
    rows=dev
    if export:
        rows+=gather(p,'retention',[chosen])+gather(p,'test',[chosen])
        assert len(rows)==111 and len({(r['route'],r['name'],r['mode']) for r in rows})==111
    buckets=defaultdict(list)
    for r in rows:
        for name in (r['name'],'total'):
            buckets[r['split'],r['mode'],name].append(r)
    out={}
    for (split,mode,name),rs in buckets.items():
        s=stats(rs)
        out.setdefault(split,{}).setdefault(mode,{})[name]=s
        print(split,mode,name,*list(s.values())[:10])
    if not export:return
    audit=accuracy(rows,chosen)
    locked(OUT/'accuracy.json',audit)
    print('Radial distance audit',audit)
    locked(OUT/'summary.json',out)
    with (OUT/'trials.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['分组','路线','方向','版本','频率Hz','停车方案','无接触过门','全程无接触到达','碰撞','跌倒',
                    '误停','超时','未启动','实际终距cm','估计终距cm','仿真秒','通过出口秒','校正次数','首次校正秒',
                    '测量帧数','局部配准计算秒','新增成功','丢失成功','来源','权重SHA256'])
        for r in rows:
            cm=lambda x:round(100*x,3) if x is not None and r['control_steps'] else ''
            w.writerow([r['split'],r['route'],r['direction'],r['name'],10 if r['name']=='D' else 5,r['mode'],
                        *(int(r[k]) for k in ('door_clean','clean','contact','fallen','false_stop','timeout','no_start')),
                        cm(r['actual_remaining_m']),cm(r['estimated_remaining_m']),round(r['elapsed_s'],3),
                        r['exit_s'],r['fixes'],r['first_fix_s'],r['fits'],round(r['fit_wall_s'],4),
                        int(r['gain']),int(r['loss']),r['source'],r['checkpoint_sha256']])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--export',action='store_true')
    main(cli.parse_args().export)
