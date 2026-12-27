"""Test the selected passage rule on the original twelve routes."""
import argparse
import csv
import json

import cv2
from go2_gs_image_nav.experiments import passage_study as study
from go2_gs_image_nav.experiments.passage_summary import counts

ds=study.ds
OUT=study.OUT
REF=ds.ROOT/'runs/ab-task-comparison/paired.jsonl'
ARMS={'same_weights':'B','improved_5':'C','improved_10':'D'}


def main(indices):
    old=ds.read(ds.OUT/'protocol.json')
    p=ds.read(study.LOCK)
    choice=ds.read(OUT/'selection.json')
    assert ds.digest(study.LOCK)==choice['protocol'] and p['inputs']==study.inputs()
    mode=choice['setting']
    rows=[json.loads(line) for line in REF.read_text().splitlines()]
    reference={(r['task_id'],ARMS[r['variant']]):r for r in rows if r['variant'] in ARMS}
    assert len(reference)==36
    routes=old['routes'][10:]
    assert len(routes)==12
    if not indices:
        summary={}
        with (OUT/'regression.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['路线','版本','原成功','对正后成功','原碰撞','对正后碰撞','原误停','对正后误停','原超时','对正后超时','对正生效帧数'])
            for name in study.PROFILES:
                a,b=[],[]
                for i,t in enumerate(routes):
                    ref=reference[t['id'],name]
                    r=ds.read(OUT/'regression'/f'{i:02d}'/(name+'.json'))
                    assert r['mode']==mode and r['name']==name and r['protocol']==choice['protocol']
                    assert r['task_id']==ref['task_id'] and r['checkpoint_sha256']==ref['checkpoint_sha256']
                    assert r['goal_marker']==ref['goal_marker'] and r['control_steps']<=1350
                    assert ref['start']==t['start'] and ref['goal']==t['goal']
                    for item in (ref,r):
                        item['clean']=(item['controller_status']=='reached' and item['actual_remaining_m']<=.22
                                       and not item['contact'] and not item['fallen'] and item['elapsed_s']<=45.)
                        item['false_stop']=item['reason']=='estimated_arrival_outside_goal'
                        item['timeout']=item['reason']=='simulation_time_limit'
                    if r['active']==0:
                        for k in ('clean','contact','fallen','reason','controller_status','elapsed_s'):
                            assert r[k]==ref[k],(t['id'],name,k,r[k],ref[k])
                    a.append(dict(ref,door_clean=False))
                    b.append(r)
                    w.writerow([f"{t['test_seed']}/{t['case']}",name,
                                *(int(item[key]) for key in ('clean','contact','false_stop','timeout')
                                  for item in (ref,r)),r['active']])
                summary[name]=dict(active_runs=sum(x['active']>0 for x in b))
                for key,group in (('base',a),(mode,b)):
                    metrics=counts(group)
                    del metrics['passed']
                    summary[name][key]=metrics
        ds.save(OUT/'regression.json',summary)
        print(summary)
        return
    assert all(i in range(12) for i in indices)
    cfg=ds.load_config()
    assert ds.digest(ds.Path(cfg['prepared'])/'navigation.npz')==old['physics']
    session=ds.Session(cfg,0,start=routes[indices[0]]['start'])
    ds._attach_association_caches(session.navigator.database)
    verified=ds.verified_associations(session.navigator.database,cfg['gsnav']['localization']['depth_alignment_weight'])
    models={'bundled':(cfg,session.navigator.policy)}
    for i in indices:
        t=routes[i]
        for name,arm in study.PROFILES.items():
            dest=OUT/'regression'/f'{i:02d}'/(name+'.json')
            if dest.exists():
                assert ds.read(dest)['protocol']==choice['protocol']
                continue
            if arm not in models:
                config=ds.load_config()
                ds.improved.configure(config,arm)
                models[arm]=(config,ds._new_policy(config,config['local_policy']['checkpoint']))
            config,policy=models[arm]
            ds.bind(session,config,ds.DEFAULT)
            events=[]
            with study.passage.alignment(session.navigator,mode,events.append):
                r=ds.trial(session,config,policy,t,True,verified,p['door'])
            r.update(name=name,mode=mode,task_id=t['id'],protocol=choice['protocol'],active=events[0]['active'])
            r['events'].extend(events)
            ds.save(dest,r)
            print(i,name,r['active'],int(r['clean']),int(r['contact']),r['reason'],flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('indices',nargs='*',type=int)
    main(parser.parse_args().indices)
