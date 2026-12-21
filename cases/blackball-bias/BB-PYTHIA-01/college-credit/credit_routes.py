"""Swap the earlier noun slots available at the last 'at', leaving later memory intact.
Focus on the three largest replicated runs, with identical natural prompts to credit.py."""
from credit import contexts,torch,load,tsv,here,sys,pack
from readouts import read
from transformers.cache_utils import DynamicCache
torch.set_num_threads(2)
@torch.inference_mode()
def run(name):
 m,t=load(name)
 def enc(s):return t.encode(s,add_special_tokens=False).ids
 c,=enc(' college');b,=enc(' work')
 natural={r['prompt']:float(r['margin']) for r in read(here/'results'/name/'credit.tsv')}
 records={(a,j,o,f,k):text for a,j,s,o,f,k,text in contexts()}
 f,w=tsv(here/'results'/name/'credit_paths.tsv','task prompt_a prompt_b slots aa ab ba bb total direct rest interaction residual')
 for task in ('evidence','last_mention'):
  cases=[]
  for (a,j,o,fr,k),txt in records.items():
   if fr!='glad_college':continue
   if task=='evidence' and k=='college':cases.append((txt,records[a,j,o,fr,'work']))
   if task=='last_mention':cases.append((txt,records[a,j,o,'glad_work',k]))
  for i in range(0,len(cases),4):
   batch=cases[i:i+4];pairs=[(enc(q),enc(r)) for q,r in batch]
   seq=[s for a in pairs for s in a]
   ids=pack(seq); lengths=torch.tensor(list(map(len,seq)))
   out=m.gpt_neox(ids,use_cache=True)
   ii=[];jj=[];slot=[]
   for z,(u,v) in enumerate(pairs):
    diffs=[j for j,(x,y) in enumerate(zip(u,v,strict=True)) if x!=y]
    assert len(diffs)==(2 if task=='evidence' else 1)
    assert all({u[d],v[d]}=={c,b} for d in diffs)
    for x,y in [(0,0),(0,1),(1,0),(1,1)]:
     ii.append(z*2+x);jj.append(z*2+y);slot.append(diffs)
   src,rest,pos=torch.tensor(ii),torch.tensor(jj),torch.tensor(slot)
   rid=torch.arange(len(src))
   def swap(x):
    y=x[rest,:,:-1,:].clone()
    for p in pos.T:y[rid,:,p,:]=x[src,:,p,:]
    return y
   kv=DynamicCache([(swap(layer.keys),swap(layer.values)) for layer in out.past_key_values.layers])
   n=lengths[rest]-1
   mask=torch.arange(ids.shape[1])[None,:]<n[:,None]
   mask[:,-1]=True
   h=m.gpt_neox(ids[rest,n][:,None],attention_mask=mask.long(),position_ids=n[:,None],past_key_values=kv,use_cache=True).last_hidden_state
   ans=m.embed_out(h[:,0,:]).float()
   for z,(q,r) in enumerate(batch):
    aa,ab,ba,bb=(ans[z*4:z*4+4,c]-ans[z*4:z*4+4,b]).tolist()
    dev=max(abs(aa-natural[q]),abs(bb-natural[r]))
    assert dev<.01,dev
    w.writerow([task,q,r,' '.join(map(str,slot[z*4])),aa,ab,ba,bb,aa-bb,((aa-ba)+(ab-bb))/2,((aa-ab)+(ba-bb))/2,aa-ab-ba+bb,dev])
 f.close()
 print(name,'done',flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:run(name)
