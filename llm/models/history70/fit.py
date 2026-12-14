"""Answer-only SFT on the source-linked history lessons. Evaluation files are not read."""
import argparse, csv, hashlib, json, os, platform, random, resource, sys, time
from pathlib import Path
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import torch
import transformers
from safetensors.torch import save_model

def model_args(p):
    p.add_argument('--gym',type=Path,required=True)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--adapter',choices=['full','qlora','lora'],default='full')

def digest(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def lines(p):
    with open(p,encoding='utf-8') as f: return [json.loads(l) for l in f]
def table(p,fields,rows):
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(fields.split())
        w.writerows(rows)

def get_qa(a):
    sys.path.insert(0,str(a.gym/'llm/models'))
    from history_sft import load
    from history_matrix import CachedQA, checksum
    from bme_cpu_assets import load_cpu_model
    a.manifest=a.gym/('cases/blackball-bias/BB-PYTHIA-01/bme-advice/cpu-models.json' if a.model=='pythia-70m' else 'cases/history-of-education/geiger/general/models.json')
    a.device='cpu'
    a.weights=a.models/a.model
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    spec=load_cpu_model(a.manifest,a.model)
    qa=load(a)
    if a.adapter!='full':
        from history_adapters import adapt
        qa.m=adapt(qa.m,a.adapter)
    qa.m.eval()
    return CachedQA(qa.m,qa.t,qa.mode),spec,checksum

def scores(qa,pairs):
    # Right padding of complete sequences. Project just states that predict answers.
    lengths=[len(p)+len(t)-1 for p,t in pairs]
    n=max(lengths)
    if n>qa.m.config.max_position_embeddings: raise ValueError('context')
    ids=torch.tensor([p+t[:-1]+[qa.eos]*(n-l) for (p,t),l in zip(pairs,lengths,strict=True)])
    mask=torch.arange(n)[None,:] < torch.tensor(lengths)[:,None]
    h=qa.m.base_model(input_ids=ids,attention_mask=mask.long(),use_cache=False).last_hidden_state
    x=torch.cat([h[i,len(p)-1:len(p)-1+len(t)] for i,(p,t) in enumerate(pairs)])
    y=torch.tensor([k for _,t in pairs for k in t])
    v=qa.m.get_output_embeddings()(x).float()
    z=-torch.nn.functional.cross_entropy(v,y,reduction='none')
    return torch.stack([r.sum() for r in z.split([len(t) for _,t in pairs])])

def run(a):
    t0=time.monotonic()
    train=lines(a.train)
    assert len({r['id'] for r in train})==len(train)==len({r['prompt'].casefold() for r in train})
    assert all(set(r)=={'id','prompt','completion'} for r in train)
    assert len(train)%a.batch==0 and a.epochs>0
    qa,spec,checksum=get_qa(a)
    enc=[qa.pair(r['prompt'],r['completion']) for r in train]
    with torch.no_grad():
        sample=enc[:3]
        err=(scores(qa,sample)-qa.scores(sample)).abs().max().item()
        if not err<0.01: raise ValueError(('answer projection check',err))
    a.out.mkdir(parents=True,exist_ok=False)
    a.save.mkdir(parents=True,exist_ok=False)
    params=[p for p in qa.m.parameters() if p.requires_grad]
    meta=dict(model=spec.repo_id,revision=spec.revision,mode=spec.prompt_mode,seed=a.seed,lr=a.lr,
        optimizer='AdamW',batch=a.batch,epochs=a.epochs,threads=a.threads,adapter=a.adapter,
        weight_decay=0,clip=1,dropout='off',precision='float32',training=digest(a.train),
        projection_check=err,runner=digest(Path(__file__)),manifest=digest(a.manifest),
        torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),
        machine=platform.machine(),trainable=sum(p.numel() for p in params),objective='SFT')
    for fn in ('history_matrix.py','history_sft.py','bme_cpu_assets.py','history_adapters.py'):
        meta[fn]=digest(a.gym/'llm/models'/fn)
    table(a.out/'setup.tsv','field value',meta.items())
    table(a.out/'encoding.tsv','id prompt_tokens target_tokens',[(r['id'],len(p),len(t)) for r,(p,t) in zip(train,enc)])
    steps=[]
    def record(epoch):
        state=checksum(qa.m)
        if epoch:
            loc=a.save/f'p{epoch}.safetensors'
            save_model(qa.m,str(loc))
            fhash=digest(loc)
        else: fhash='base'
        with (a.out/'states.tsv').open('a') as f:
            if not epoch: print('epoch\tstep\tstate\tfile',file=f)
            print(epoch,len(steps),state,fhash,sep='\t',file=f)
    record(0)
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=0.,foreach=False)
    rng=random.Random(a.seed)
    order=list(range(len(train)))
    print('start',spec.repo_id,len(enc),meta['trainable'],'max check difference',err,flush=True)
    with (a.out/'trace.tsv').open('x') as log:
        print('pass\tstep\tids\ttokens\tloss\tgrad_norm',file=log)
        for epoch in range(1,a.epochs+1):
            rng.shuffle(order)
            tot=mass=0
            for pos in range(0,len(order),a.batch):
                inds=order[pos:pos+a.batch]
                pack=[enc[i] for i in inds]
                n=sum(len(t) for p,t in pack)
                opt.zero_grad(set_to_none=True)
                loss=-scores(qa,pack).sum()/n
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                steps.append(loss.item())
                print(epoch,len(steps),' '.join(train[i]['id'] for i in inds),n,loss.item(),norm.item(),sep='\t',file=log,flush=True)
                tot+=loss.item()*n
                mass+=n
            print(epoch,round(tot/mass,5),'elapsed',round(time.monotonic()-t0,2),'peak_kib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
            if epoch in (4,8,a.epochs): record(epoch)
    print('completed',round(time.monotonic()-t0,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    model_args(p)
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--save',type=Path,required=True)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--epochs',type=int,default=16)
    p.add_argument('--batch',type=int,default=5)
    run(p.parse_args())
