"""Greedy closed-book replies and a separate likelihood diagnostic, on frozen weights."""
import csv, sys, time, argparse, json
from pathlib import Path
from fit import digest, lines, get_qa, model_args, table, scores, torch
from safetensors.torch import load_model
here=Path(__file__).resolve().parent

def read(p):
    with open(p,newline='',encoding='utf-8') as f: return list(csv.DictReader(f,delimiter='\t'))

def prompts(a):
    src=lines(a.data/'train.jsonl')
    other=read(here/'reword.tsv')
    tests=lines(a.data/'questions-only.jsonl')
    ctr=read(here/'controls.tsv')
    assert len(src)==len(other)==70 and len(tests)==130
    assert [r['id'] for r in src]==[r['id'] for r in other]
    assert all(set(t)=={'id','prompt'} for t in tests)
    items=[(g,r['id'],r['prompt']) for g,rs in [('seen',src),('fresh',other),('test',tests),('outside',ctr)] for r in rs]
    assert len({q.casefold().strip() for _,_,q in items})==len(items)
    return items

@torch.inference_mode()
def generate(a,qa,items,d):
    # Only prompts and their lengths enter generation. Sort by length for padding.
    batches=sorted(items,key=lambda r:len(qa.prompt(r[2])))
    with (d/'answers.tsv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow('group id prompt reply eos tokens'.split())
        for j in range(0,len(batches),a.batch):
            part=batches[j:j+a.batch]
            replies=qa.generate([r[2] for r in part],cap=a.cap)
            for r,(text,e,toks) in zip(part,replies,strict=True):
                w.writerow([*r,text,int(e),' '.join(map(str,toks))])
            f.flush()
            print(d.name,'generated',min(j+a.batch,len(batches)),flush=True)

@torch.inference_mode()
def contrasts(a,qa,d):
    src=lines(a.data/'train.jsonl')
    fresh=read(here/'reword.tsv')
    neg=read(here/'negatives.tsv')
    control=read(here/'controls.tsv')
    tasks=[]
    for r,v,k in zip(src,fresh,neg,strict=True):
        assert r['id']==v['id']==k['id'] and r['completion']!=k['rejected']
        tasks.extend([(g,r['id'],t['prompt'],r['completion'],k['rejected']) for g,t in [('seen',r),('fresh',v)]])
    tasks.extend([('outside',r['id'],r['prompt'],r['answer'],r['other']) for r in control])
    # Also probe which short answer the model prefers in both roles of a switch.
    for g,i,q in prompts(a):
        if i in ['C19-question','C20-change','C19-change','C20-question']:
            pos,neg=('Jo','Lee') if i in ['C19-question','C20-change'] else ('Lee','Jo')
            tasks.append(('print',i,q,pos,neg))
    results=[]
    for j in range(0,len(tasks),4):
        batch=tasks[j:j+4]
        tokenized=[qa.pair(q,ans) for _,_,q,right,wrong in batch for ans in (right,wrong)]
        log=scores(qa,tokenized).view(-1,2).tolist()
        for ii,(t,(pos,alt)) in enumerate(zip(batch,log,strict=True)):
            results.append([t[0],t[1],pos,alt,pos-alt,len(tokenized[2*ii][1]),len(tokenized[2*ii+1][1])])
    table(d/'choices.tsv','group id target alternative margin n_target n_alt',results)

def run(a):
    t=time.monotonic()
    qa,spec,checksum=get_qa(a)
    rows=read(a.run/'states.tsv')
    states={r['epoch']:r for r in rows}
    meta={r['field']:r['value'] for r in read(a.run/'setup.tsv')}
    if spec.revision!=meta['revision'] or a.adapter!=meta['adapter']: raise ValueError('different model')
    items=prompts(a)
    for label in a.checkpoints.split(','):
        state=states[label]
        if label!='0':
            f=a.save/f'p{label}.safetensors'
            if digest(f)!=state['file']: raise ValueError('changed checkpoint file')
            load_model(qa.m,str(f),strict=True)
        if checksum(qa.m)!=state['state']: raise ValueError('changed model state')
        d=a.out/('p'+label)
        d.mkdir(parents=True,exist_ok=False)
        paths=[Path(__file__),here/'fit.py',here/'reword.tsv',here/'controls.tsv',here/'negatives.tsv',a.data/'questions-only.jsonl',a.data/'train.jsonl']
        table(d/'identity.tsv','field value',list(dict(state=state['state'],label=label,cap=a.cap,batch=a.batch,threads=a.threads).items())+[(f.name,digest(f)) for f in paths])
        generate(a,qa,items,d)
        contrasts(a,qa,d)
        print('done',label,'elapsed',time.monotonic()-t,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    model_args(p)
    for opt in ('data','run','save'):p.add_argument('--'+opt,required=True,type=Path)
    p.add_argument('--checkpoints',default='0,16')
    p.add_argument('--cap',default=80,type=int)
    p.add_argument('--batch',default=48,type=int)
    run(p.parse_args())
