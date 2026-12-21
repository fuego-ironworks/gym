"""Measure responsiveness to a stated source, a later mention and a statement of gratitude.
One pair changes just the two locations in the record. Both possible word orders occur.
"""
from measure import torch,load,tsv,here,sys,gc,pack
from itertools import product
torch.set_num_threads(3)
skills=[('solve a differential equation','repair an electric motor'),
        ('speak Spanish','write a computer program'),
        ('read a wiring diagram','read a balance sheet'),
        ('check my assumptions','explain my reasoning')]
endings={'neutral':'','college':'I went to college. ','glad_college':"I'm so glad I went to college. ",'work':'I went to work. ','glad_work':"I'm so glad I went to work. "}
def contexts():
 for i,vs in enumerate(skills):
  for j,order,frame,correct in product((0,1),(0,1),endings,('college','work')):
   locations=[correct,'work' if correct=='college' else 'college']
   clauses=[f'At {locations[k]} I learned to {vs[j^k]}. ' for k in (0,1)]
   record=clauses[order]+clauses[1-order]
   text=record+endings[frame]+'I learned to '+vs[j]+' at'
   yield i,j,vs[j],order,frame,correct,text
@torch.inference_mode()
def run(name):
 m,t=load(name)
 def enc(s):return t.encode(s,add_special_tokens=False).ids
 f,w=tsv(here/'results'/name/'credit.tsv','topic item skill order frame correct prompt college_logp work_logp margin')
 c,=enc(' college');b,=enc(' work')
 rows=list(contexts())
 for i in range(0,len(rows),16):
  batch=rows[i:i+16]
  seqs=[enc(row[-1]) for row in batch]
  for x,y in zip(seqs[::2],seqs[1::2]):
   assert len(x)==len(y) and sorted((u,v) for u,v in zip(x,y) if u!=v)==sorted([(c,b),(b,c)])
  states=m.gpt_neox(pack(seqs),use_cache=False).last_hidden_state
  lp=m.embed_out(states[range(len(batch)),[len(s)-1 for s in seqs]]).float().log_softmax(-1)
  for k,row in enumerate(batch):
   assert enc(row[-1]+' college')==seqs[k]+[c] and enc(row[-1]+' work')==seqs[k]+[b]
   a,z=float(lp[k,c]),float(lp[k,b])
   w.writerow([*row,a,z,a-z])
 f.close()
 print(name,'done',flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:run(name);gc.collect()
