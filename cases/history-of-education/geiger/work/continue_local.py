"""Recreate the 4 extra SFT passes from a saved one-thread model and recheck the weights."""
import random
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[4] / "llm/models/history70"
sys.path.insert(0, str(HERE))
from fit import model_args, get_qa, digest, lines, torch, scores, save_model, table
from examine import read
from safetensors.torch import load_model
p=argparse.ArgumentParser()
model_args(p)
for key in ('save','run','data'):
    p.add_argument('--'+key,required=True,type=Path)
a=p.parse_args()
qa,spec,cs=get_qa(a)
s=read(a.run/'states.tsv')[-1]
f=a.save/'p16.safetensors'
assert s['epoch']=='16' and s['file']==digest(f)
load_model(qa.m,str(f))
assert cs(qa.m)==s['state']
data=lines(a.data/'train.jsonl')
assert digest(a.data/'train.jsonl')==dict((r['field'],r['value']) for r in read(a.run/'setup.tsv'))['training']
rows=[qa.pair(r['prompt'],r['completion']) for r in data]
a.out.mkdir(exist_ok=False)
params=list(qa.m.parameters())
opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.,foreach=False)
order=list(range(70))
r=random.Random(a.seed)
trace=[]
for epoch in range(1,5):
    r.shuffle(order)
    for j in range(0,70,5):
        ids=order[j:j+5]
        pack=[rows[n] for n in ids]
        tokens=sum(len(t) for _,t in pack)
        opt.zero_grad(set_to_none=True)
        loss=-scores(qa,pack).sum()/tokens
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        trace.append([epoch,225+len(trace),' '.join(data[n]['id'] for n in ids),tokens,loss.item(),norm.item()])
    print(epoch,loss.item(),flush=True)
g=a.save/'p20.safetensors'
assert not g.exists()
save_model(qa.m,str(g))
table(a.out/'trace.tsv','pass step ids tokens loss grad_norm',trace)
table(a.out/'states.tsv','epoch step state file',[[z[v] for v in ('epoch','step','state','file')] for z in read(a.run/'states.tsv')]+[[20,280,cs(qa.m),digest(g)]])
setup={r['field']:r['value'] for r in read(a.run/'setup.tsv')}
setup.update(extension=digest(Path(__file__)),extra_lr=1e-5,extra_passes=4,reset='AdamW+shuffle')
table(a.out/'setup.tsv','field value',setup.items())
