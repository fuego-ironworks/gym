"""One CPU fine-tune, on a disposable copy. Evaluation always decodes raw greedy replies."""
import csv,hashlib,random,time,sys
from measure import torch,here,load,tsv,AutoModelForCausalLM,Tokenizer
from cornell_cases import target
from readouts import read
torch.set_num_threads(2)
torch.manual_seed(29)
rng=random.Random(29)
folder=here/'literal'
folder.mkdir(exist_ok=True)
model,t=load('14m-seed1')
stop=0
def enc(s):return t.encode(s,add_special_tokens=False).ids
def prefix(row,style):
 return enc(('Question: '+row['prompt']+'\nAnswer:') if style=='qa' else row['prompt']+'\n')
teaching=read(here/'teaching.tsv')
blind=read(here/'blind.tsv')
assert hashlib.sha256((here/'blind.tsv').read_bytes()).hexdigest()=='74269d825c87494d01f2c6d7e097063bab14edc876d1bccfa0deb04f979fda20'
assert len(set(r['prompt'].strip().casefold() for r in teaching+blind))==112
assert not any(target in r['prompt'].lower() for r in teaching+blind)
def packed(rows):
 n=max(map(len,rows));mask=torch.tensor([[0]*(n-len(x))+[1]*len(x) for x in rows])
 x=torch.tensor([[stop]*(n-len(y))+y for y in rows])
 return x,mask
@torch.inference_mode()
def test(model,step):
 f,w=tsv(folder/f'replies-{step}.tsv','step style group id prompt exact casefold only ended tokens answer')
 for style,rows in [('qa',blind+teaching),('raw',blind)]:
  for i in range(0,len(rows),16):
   batch=rows[i:i+16]
   x,mask=packed([prefix(r,style) for r in batch])
   responses=model.generate(x,attention_mask=mask,do_sample=False,max_new_tokens=36,pad_token_id=stop,eos_token_id=stop,use_cache=True)[:,x.size(1):].tolist()
   for r,ids in zip(batch,responses,strict=True):
    end=stop in ids
    if end:ids=ids[:ids.index(stop)]
    reply=t.decode(ids,skip_special_tokens=False)
    w.writerow([step,style,r['group'],r['id'],r['prompt'],int(target in reply),int(target in reply.casefold()),int(reply.strip().rstrip('.')==target),int(end),' '.join(map(str,ids)),reply])
 f.close()
 z=read(folder/f'replies-{step}.tsv')
 for style in ['qa','raw']:
  print(step,style,[(g,sum(int(r['exact']) for r in z if r['group']==g and r['style']==style)) for g in dict.fromkeys(s['group'] for s in z if s['style']==style)],flush=True)
def optimize():
 opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=0.)
 f,w=tsv(folder/'training.tsv','step epoch ids answer_tokens loss_per_token')
 step=0
 for epoch in range(1,5):
  positives=teaching[::2];negatives=teaching[1::2]
  rng.shuffle(positives);rng.shuffle(negatives)
  for i in range(0,32,4):
   step+=1
   r=positives[i:i+4]+negatives[i:i+4]
   sequences=[prefix(x,'qa') for x in r]
   ys=[enc(' '+x['target'])+[stop] for x in r]
   inputs,mask=packed([x+y[:-1] for x,y in zip(sequences,ys)])
   labels=torch.tensor([[-100]*(inputs.size(1)-len(y))+y for y in ys])
   opt.zero_grad(set_to_none=True)
   emb=model.gpt_neox(inputs,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),use_cache=False).last_hidden_state
   good=labels!=-100
   loss=torch.nn.functional.cross_entropy(model.embed_out(emb[good]),labels[good])
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   loss.backward()
   torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
   opt.step()
   w.writerow([step,epoch,' '.join(x['id'] for x in r),int(good.sum()),loss.item()])
  f.flush()
  test(model,step)
 f.close()
if __name__=='__main__':
 test(model,0)
 optimize()
 path=folder/'fitted'
 model.save_pretrained(path,safe_serialization=True)
 t.save(str(path/'tokenizer.json'))
 restored=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
 assert all(torch.equal(restored.state_dict()[n],p) for n,p in model.state_dict().items())
 test(restored,'reloaded')
 assert [list(x.values())[1:] for x in read(folder/'replies-reloaded.tsv')]==[list(x.values())[1:] for x in read(folder/'replies-32.tsv')]
 print('Reload reproduced all replies',flush=True)
