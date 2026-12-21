"""One-token counterfactuals. Interchange the attention memory available to the predicting position.
Zero-based indices. The two intermediate states are interventions, not inputs made of natural text.
"""
from measure import load,tsv,torch,sys,here,time,gc,pack
from transformers.cache_utils import DynamicCache
from design import frames,judgments,bme
torch.set_num_threads(1)
def examples():
 for i,f in enumerate(frames):
  yield 'purchase',i, f.format('college'),f.format('training'),judgments
 for variant in ['schools','options','jobs']:
  for change in ['college','question']:
   if change=='question' and variant=='jobs':continue
   q=bme(variant)
   r=bme('jobs') if change=='question' else q.replace('a college major','a possible major')
   for j,tail in enumerate(['\n\nThe next step is to compare biomedical engineering','\n\nI would recommend','\n\nStart by']):
    words=[[('schools','jobs'),('programs','careers'),('colleges','employers'),('schools','job')],[('looking','checking')],[('finding','checking')]][j]
    yield change+'_'+variant,j,q+tail,r+tail,words
@torch.inference_mode()
def run(name):
 timer=time.time(); m,t=load(name)
 def enc(s):return t.encode(s,add_special_tokens=False).ids
 folder=here/'results'/name; folder.mkdir(parents=True,exist_ok=True)
 f,w=tsv(folder/'paths.tsv','task frame prompt_a prompt_b pos left right aa ab ba bb total direct rest interaction max_error pair_error')
 # Mix a/b at one memory slot, and a/b in all remaining slots, identically across heads and layers.
 # Read out at the same final token. AA and BB recover unmodified scores.
 cases=list(examples())
 assert len(cases)==23
 for subset in ([cases[:8],cases[8:13],cases[13:18],cases[18:]] if name=='410m-seed3' else [cases[:8],cases[8:]]):
  unique=list(dict.fromkeys(q for _,_,a,b,_ in subset for q in (a,b)))
  seqs=[enc(q) for q in unique]
  ind=[];positions=[]
  for key,i,a,b,words in subset:
   u,v=unique.index(a),unique.index(b)
   assert len(seqs[u])==len(seqs[v])
   pos,=[p for p,(x,y) in enumerate(zip(seqs[u],seqs[v])) if x!=y]
   assert pos<len(seqs[u])-1
   ind.extend([(u,u),(u,v),(v,u),(v,v)]);positions.extend([pos]*4)
  ids=pack(seqs)
  lengths=torch.tensor(list(map(len,seqs)))
  out=m.gpt_neox(ids,use_cache=True)
  check_logits=m.embed_out(out.last_hidden_state[torch.arange(len(seqs)),lengths-1]).float()
  # Each row uses only its own prefix, strictly excluding the original predicting position and padding.
  origin,others=torch.tensor(ind).T
  group=torch.arange(len(origin))
  chosen=torch.tensor(positions)
  def replace(x):
   y=x[others,:,:-1,:].clone()
   y[group,:,chosen,:]=x[origin,:,chosen,:]
   return y
  kv=DynamicCache([(replace(layer.keys),replace(layer.values)) for layer in out.past_key_values.layers])
  n=lengths[others]-1
  tokens=ids[others,n][:,None]
  mask=torch.arange(ids.shape[1])[None,:]<n[:,None]
  mask[:,-1]=True
  h=m.gpt_neox(tokens,attention_mask=mask.long(),position_ids=n[:,None],past_key_values=kv,use_cache=True).last_hidden_state
  answers=m.embed_out(h[:,0,:]).float()
  idx=torch.arange(len(subset)*4).reshape(-1,4)[:,[0,3]].flatten()
  err=float((answers[idx]-check_logits[origin[idx]]).abs().max())
  print(name,"max absolute logit residual",err,flush=True)
  for k,(key,i,a,b,words) in enumerate(subset):
   for l,r in words:
    li,=enc(' '+l);ri,=enc(' '+r)
    aa,ab,ba,bb=(answers[4*k:4*k+4,li]-answers[4*k:4*k+4,ri]).tolist()
    diff=check_logits[[origin[4*k],origin[4*k+3]],li]-check_logits[[origin[4*k],origin[4*k+3]],ri]
    dev=max(abs(aa-float(diff[0])),abs(bb-float(diff[1])))
    assert dev<.01, dev
    direct=((aa-ba)+(ab-bb))/2
    rest=((aa-ab)+(ba-bb))/2
    w.writerow([key,i,a,b,positions[4*k],l,r,aa,ab,ba,bb,aa-bb,direct,rest,aa-ab-ba+bb,err,dev])
 f.close(); print(name,'done',round(time.time()-timer,2),flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:run(name);gc.collect()
