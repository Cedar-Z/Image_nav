"""Compare both frozen methods, labelling the supplementary arm explicitly."""
import csv
import json
from statistics import median

from reliability_summary import (OUT, LOCK, CHOICE, ALGO, read, digest, verify_inputs,
                                 gather, stats, select)


def main():
    p=read(LOCK)
    verify_inputs(p)
    primary=select(p)
    selection=read(CHOICE)
    assert selection['algorithm']==digest(ALGO)
    rows,events=gather(p,'dev',p['methods'])
    new,changes=gather(p,'test',p['methods'])
    for r in new:
        trial=read(OUT.parents[1]/r['source'])
        assert trial.get('secondary',False)==(r['mode'] not in ('base',primary))
    rows+=new
    events+=changes
    assert len(rows)==102==len({r['source'] for r in rows})
    results=list(stats(rows,events))
    for s in results:
        def applies(item):
            return (item['group']==s['group'] and item['mode']==s['mode'] and
                    s['profile'] in ('both',item['profile']))
        selected=[r for r in rows if applies(r)]
        differences=[e for e in events if applies(e)]
        # Compare only identical pose priors on the first common accepted fix.
        # Later paths can diverge and cannot be paired by correction number.
        deltas=[]
        if s['mode']!='base':
            for r in selected:
                path=OUT.parents[1]/r['source']
                base=path.with_name(r['profile']+'-base.json')
                def first(path):
                    return next((e for e in read(path)['events'] if e['event']=='measurement'
                                 and e['decision']=='corrected'),None)
                a,b=first(base),first(path)
                if a and b and a['sim_time_s']==b['sim_time_s'] and a['before']==b['before'] and a['truth']==b['truth']:
                    from math import dist
                    deltas.append(100*(dist(b['after'][:2],b['truth'][:2])-dist(a['after'][:2],a['truth'][:2])))
        s['common_first_fix']=len(deltas)
        s['common_better']=sum(d<0 for d in deltas)
        s['common_worse']=sum(d>0 for d in deltas)
        s['common_median_change_cm']=round(median(deltas),3) if deltas else None
        s['started']=sum(not r['no_start'] for r in selected)
        s['final_error_over_5cm']=sum(r['final_distance_error_cm']>5 for r in selected
                                      if r['final_distance_error_cm'] is not None and not r['no_start'])
        s['worst_position_change_cm']=max((e['change_cm'] for e in differences),default=None)
    for key,data in [('all_trials',rows),('all_corrections',events),('all_summary',results)]:
        for r in data:
            r['role']=('development' if r['group']=='dev' else 'baseline' if r['mode']=='base'
                       else 'primary' if r['mode']==primary else 'supplementary')
        with (OUT/(key+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(json.dumps(dict(trials=len(rows),updates=len(events),primary=primary)))


if __name__=='__main__':
    main()
