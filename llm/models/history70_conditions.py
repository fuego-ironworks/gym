"""Additional controlled assignments for the history70 corpus, run separately."""
import argparse, csv, hashlib, json, os, random, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from history70.study import execute,HERE,TRAIN
sys.path.insert(0,str(HERE))

def validate(data):
    tr=data/'train.jsonl'
    if hashlib.sha256(tr.read_bytes()).hexdigest()!=TRAIN:raise ValueError('training file changed')
    base=[json.loads(r) for r in tr.read_text().splitlines()]
    def read(name):
        with (HERE/name).open(newline='',encoding='utf-8') as f:
            rows=list(csv.DictReader(f,delimiter='\t'))
        if [r['id'] for r in base]!=[r['id'] for r in rows]:raise ValueError('order')
        return rows
    return base,read('variants.tsv'),read('negatives.tsv')

def setup(a):
    from bme_cpu_assets import load_cpu_model,acquire_cpu_model
    model='pythia-14m'
    a.out.mkdir(parents=True,exist_ok=False)
    execute('export_lessons.py',a.syllabus,a.out/'data')
    if a.models is None:
        spec=load_cpu_model(a.gym/'cases/history-of-education/geiger/general/models.json',model)
        path=acquire_cpu_model(spec)
        a.models=a.out.parent/(a.out.name+'-model')
        a.models.mkdir(exist_ok=False)
        (a.models/model).symlink_to(path.resolve(),target_is_directory=True)
    a.save=a.out.parent/(a.out.name+'-weights')
    a.save.mkdir(exist_ok=False)
    a.data=a.out/'data'
    a.model=model
    a.seed=7
    a.adapter=a.arm if a.arm in ('qlora','lora') else 'full'
    return validate(a.data)

def experiment(a):
    src,vv,nn=setup(a)
    from fit import torch,get_qa,table,digest,scores,save_model
    from examine import run as assess
    qa,spec,checksum=get_qa(a)
    ids=list(range(70))
    assert all(x['id'].startswith(('LH','JS','EN','EA','OB')) for x in src[50:])
    # Reuse the projection and prompt tokenizer from the full SFT fit.
    pos=[[qa.pair(q,r['completion']) for q in (r['prompt'],v['one'],v['two'])] for r,v in zip(src,vv)]
    neg=[qa.pair(r['prompt'],n['rejected']) for r,n in zip(src,nn)]
    params=[p for p in qa.m.parameters() if p.requires_grad]
    fit=a.out/'fit'
    fit.mkdir()
    meta=dict(revision=spec.revision,model=spec.repo_id,adapter=a.adapter,arm=a.arm,
              trainable=sum(p.numel() for p in params),batch=5,threads=a.threads,seed=a.seed,
              lr=1e-4,beta=0.1,weight_decay=0,clip=1,dropout='off',training=TRAIN,
              runner=digest(Path(__file__)),variants=digest(HERE/'variants.tsv'),rejects=digest(HERE/'negatives.tsv'),
              torch=torch.__version__,transformers=__import__('transformers').__version__)
    table(fit/'setup.tsv','field value',meta.items())
    states=[(0,0,checksum(qa.m),'base')]
    trace=[]
    def capture(tag):
        f=a.save/f'p{tag}.safetensors'
        save_model(qa.m,str(f))
        states.append((tag,len(trace),checksum(qa.m),digest(f)))
    def stage(group,objective,passes,lr=1e-4,marks=()):
        rng=random.Random(a.seed)
        order=group.copy()
        train_dpo=objective=='dpo'
        if train_dpo:
            ref={}
            with torch.no_grad():
                for i in range(0,len(group),5):
                    idx=group[i:i+5]
                    u=scores(qa,[x for j in idx for x in (pos[j][0],neg[j])]).view(-1,2)
                    ref.update(zip(idx,(u[:,0]-u[:,1]).tolist()))
            table(fit/'reference.tsv','id gap',[(src[i]['id'],ref[i]) for i in group])
        opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.,foreach=False)
        for e in range(1,passes+1):
            rng.shuffle(order)
            k=(e-1)%3 if objective=='vary' else 0
            for i in range(0,len(order),5):
                idx=order[i:i+5]
                pack=[pos[j][k] for j in idx]
                opt.zero_grad(set_to_none=True)
                n=sum(len(t) for _,t in pack)
                if train_dpo:
                    u=scores(qa,[x for j in idx for x in (pos[j][0],neg[j])]).view(-1,2)
                    delta=u[:,0]-u[:,1]-torch.tensor([ref[j] for j in idx])
                    loss=-torch.nn.functional.logsigmoid(0.1*delta).mean()
                else:
                    loss=-scores(qa,pack).sum()/n
                loss.backward()
                g=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                trace.append([objective,e,len(trace)+1,' '.join(src[j]['id'] for j in idx),k,n,loss.item(),g.item()])
            print(a.arm,e,len(trace),trace[-1][-2],flush=True)
            if e in marks: capture(e)
    if a.arm=='serial':
        stage(ids[50:],'sft',16)
        capture(20)
        stage(ids[:50],'sft',16)
        capture(70)
    elif a.arm=='after':
        # Change just the objective for the last four passes relative to extra SFT.
        stage(ids,'sft',16)
        capture(16)
        stage(ids,'dpo',4,lr=1e-5)
        capture(20)
    elif a.arm=='more':
        stage(ids,'sft',16)
        capture(16)
        stage(ids,'sft',4,lr=1e-5)
        capture(20)
    else:
        stage(ids,a.arm if a.arm in ('vary','dpo') else 'sft',16,marks=(4,8,16) if a.arm=='fixed' else (16,))
    table(fit/'states.tsv','epoch step state file',states)
    table(fit/'trace.tsv','objective pass step ids variant preferred_tokens loss grad_norm',trace)
    todo={'serial':'20,70','qlora':'0,16','after':'20','more':'20','fixed':'0,4,8,16'}.get(a.arm,'16')
    opts=SimpleNamespace(**vars(a))
    opts.run=fit
    opts.out=a.out/'eval'
    opts.checkpoints=todo
    opts.cap=80
    opts.batch=48
    assess(opts)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('gym','syllabus','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--models',type=Path)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--arm',choices=['fixed','serial','vary','dpo','after','more','qlora','lora'],required=True)
    experiment(p.parse_args())
