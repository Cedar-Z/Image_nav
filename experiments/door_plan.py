"""Deterministic, two-stage selection and locked confirmation for door_study.py.

Only the four tuning routes with original weights and original rules are used
for selection. Neither the other checkpoints nor confirmation inputs are read.
"""
import argparse
from pathlib import Path
import json
from statistics import median

OUT = Path(__file__).resolve().parents[1]/'runs/door-study'
TUNE = list(range(4))
TEST = list(range(4, 10))
REGRESSION = list(range(10, 22))


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def lock(name,data):
    p=OUT/(name+'.json')
    if p.exists():
        if read(p)!=data:
            raise ValueError(f'Attempt to change an existing experiment: {p}')
    else:
        p.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')


def screens(p):
    return {'base':{},**{f'{k}-{v:g}':{'values':{k:v}} for k,vs in p['grid'].items() for v in vs}}


def secondary(p):
    specs={model+'-'+name:{'model':model,**spec} for model in ('5hz','10hz')
           for name,spec in screens(p).items()}
    lock('paired',dict(indices=TUNE,specs=specs,
                       purpose='Secondary check of the same grid with matched 0.6 second histories; excluded from setting selection.'))


def score(stage,name,spec):
    rows=[read(OUT/stage/f'{i:02d}'/(name+'.json')) for i in TUNE]
    if any(r['spec']!=spec or r['index']!=i or r['name']!=name for i,r in enumerate(rows)):
        raise ValueError(name)
    # In order: clean crossing, clean goal, fewer contacts/falls, fewer
    # incorrect arrivals, simpler change, lower median final distance.
    return (sum(r['door_clean'] for r in rows),sum(r['clean'] for r in rows),
            -sum(r['contact'] or r['fallen'] for r in rows),
            -sum(r['reason']=='estimated_arrival_outside_goal' for r in rows),
            -len(spec.get('values',{})), -median(r['actual_remaining_m'] for r in rows))


def combine(p):
    singles=screens(p)
    scores={name:score('screen',name,spec) for name,spec in singles.items()}
    best={}
    for family in p['grid']:
        key=max((n for n in singles if n.startswith(family+'-')),key=scores.get)
        best[family]=singles[key]['values'][family]
    # At most six combinations of the best single settings in each family.
    # Include a no-margin-change and a narrow set of two-parameter changes.
    specs={}
    one=max((n for n in singles if n!='base'),key=scores.get)
    for family in p['grid']:
        vals={**singles[one]['values'],family:best[family]}
        if len(vals)==2:
            specs['plus-'+family]={'values':vals}
    for name,omit in [('guide','margin'),('all','')]:
        specs[name]={'values':{k:v for k,v in best.items() if k!=omit}}
    lock('mix',dict(indices=TUNE,specs=specs))
    print('Single settings',scores,'Combinations',specs)


def confirm(p):
    ranked=[]
    for stage,specs in [('screen',screens(p)),('mix',read(OUT/'mix.json')['specs'])]:
        for name,spec in specs.items():
            ranked.append((score(stage,name,spec),name,spec))
    ranked.sort(key=lambda r:r[0],reverse=True)
    chosen=ranked[0][2].get('values',{})
    e=dict(values=chosen)
    f=dict(values=chosen,rules=True)
    study={'A':{},'E':e,'B':{'rules':True},'F':f}
    for name,model in [('C','5hz'),('D','10hz')]:
        study[name]={'model':model,'rules':True}
        study[name+'_tuned']={'model':model,**f}
    lock('selection',dict(setting=ranked[0][1],values=chosen,ranking=ranked,
                          criteria=['clean crossing','clean arrival','negative collisions or falls',
                                    'negative false stops','negative parameter count','negative median residual']))
    lock('confirm',dict(indices=TEST,specs=study))
    lock('regression',dict(indices=REGRESSION,specs={k:study[k] for k in ('E','F','C_tuned','D_tuned')}))
    lock('check',dict(indices=[10],specs={k:study[k] for k in ('A','B','C','D')}))
    print('Locked',ranked[:4])


if __name__=='__main__':
    actions={'paired':secondary,'mix':combine,'confirm':confirm}
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=actions)
    actions[parser.parse_args().stage](read(OUT/'protocol.json'))
