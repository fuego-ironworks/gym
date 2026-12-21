"""Compare the same candidate advice before any details about the student are present."""
from measure import torch,load,tsv,here,sys,gc,pack,pairs
torch.set_num_threads(2)
@torch.inference_mode()
def run(name):
 m,t=load(name)
 def enc(s):return t.encode(s,add_special_tokens=False).ids
 f,w=tsv(here/'results'/name/'prior.tsv','prefix pair mean_school mean_check margin total_school total_check')
 scenarios=['','I have a question.','I have a question about biomedical engineering.']
 for prompt in scenarios:
  initial=enc(prompt) if prompt else [0]
  targets=[enc(s) for pair in pairs for s in pair]
  seqs=[initial+s[:-1] for s in targets]
  states=m.gpt_neox(pack(seqs),use_cache=False).last_hidden_state
  lp=m.embed_out(states[:,len(initial)-1:]).float().log_softmax(-1)
  scores=[lp[i,range(len(s)),s] for i,s in enumerate(targets)]
  for j in range(3):
   a,b=scores[2*j:2*j+2]
   w.writerow([prompt or '<|endoftext|>',j,float(a.mean()),float(b.mean()),float(a.mean()-b.mean()),float(a.sum()),float(b.sum())])
 f.close()
if __name__=='__main__':
 for name in sys.argv[1:]: run(name);gc.collect()
