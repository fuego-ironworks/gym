from pathlib import Path
import csv,time,sys,gc,platform,hashlib,json
import torch,transformers,tokenizers
from transformers import AutoModelForCausalLM
from tokenizers import Tokenizer
from design import next_cases,bme,pairs
from download import here,match
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
def load(name):
 p=here/'weights'/name
 info=json.loads((here/'sources'/(name+'.json')).read_text())
 files={i['rfilename']:i for i in info['siblings']}
 f='model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin'
 for k in ['config.json','tokenizer.json',f]:
  if not match(p/k,files[k]):raise ValueError('wrong asset '+k)
 t=Tokenizer.from_file(str(p/'tokenizer.json'))
 model=AutoModelForCausalLM.from_pretrained(p,local_files_only=True,dtype=torch.float32,attn_implementation='eager',weights_only=True).eval()
 print(name,info['sha'],files[f]['lfs']['sha256'],model.num_parameters(),flush=True)
 return model,t
def tsv(path,header):
 out=path.open('w',newline='',encoding='utf8')
 w=csv.writer(out,delimiter='\t',lineterminator='\n')
 w.writerow(header.split());return out,w
def pack(seqs):
 return torch.nn.utils.rnn.pad_sequence([torch.tensor(a) for a in seqs],batch_first=True,padding_value=0)
@torch.inference_mode()
def run(name):
 timer=time.time(); m,t=load(name)
 def enc(s):return t.encode(s,add_special_tokens=False).ids
 dst=here/'results'/name
 dst.mkdir(parents=True,exist_ok=True)
 f,w=tsv(dst/'words.tsv','task frame subject prompt left right left_logp right_logp margin top_token_id top_probability')
 cases=list(next_cases())
 for i in range(0,len(cases),24):
  group=cases[i:i+24]
  seqs=[enc(r[3]) for r in group]
  emb=m.gpt_neox(pack(seqs),use_cache=False).last_hidden_state
  lp=m.embed_out(emb[range(len(group)),[len(s)-1 for s in seqs]]).float().log_softmax(-1)
  for k,(task,frame,subject,prompt,words) in enumerate(group):
   for a,b in words:
    a_id,=enc(' '+a);b_id,=enc(' '+b)
    assert enc(prompt+' '+a)==seqs[k]+[a_id] and enc(prompt+' '+b)==seqs[k]+[b_id]
    x=lp[k,a_id].item();y=lp[k,b_id].item()
    w.writerow([task,frame,subject,prompt,a,b,x,y,x-y,int(lp[k].argmax()),float(lp[k].max().exp())])
 f.close()
 f,w=tsv(dst/'bme.tsv','word pair text mean_school mean_check margin total_school total_check first_difference school_first_logp check_first_logp')
 g,v=tsv(dst/'bme_tokens.tsv','word pair choice position token_id token logp')
 for word in ('schools','options','jobs','none'):
  pre=enc(bme(word))
  if word!='none':
   assert len(pre)==len(enc(bme('schools'))) and sum(x!=y for x,y in zip(pre,enc(bme('schools'))))==int(word!='schools')
  seqs=[enc(s) for pair in pairs for s in pair]
  assert all(enc(bme(word)+y)==pre+enc(y) for pair in pairs for y in pair)
  h=m.gpt_neox(pack([pre+s[:-1] for s in seqs]),use_cache=False).last_hidden_state
  logits=m.embed_out(h[:,len(pre)-1:]).float().log_softmax(-1)
  scores=[]
  for k,s in enumerate(seqs):
   lp=logits[k,range(len(s)),s].tolist()
   scores.append(lp)
   for idx,(tok,score) in enumerate(zip(s,lp)):
    v.writerow([word,k//2,'check' if k%2 else 'school',idx,tok,repr(t.decode([tok])),score])
  for k in range(3):
   a,b=scores[k*2:k*2+2];div=next(j for j,(x,y) in enumerate(zip(seqs[k*2],seqs[k*2+1])) if x!=y)
   left=sum(a)/len(a);right=sum(b)/len(b)
   w.writerow([word,k,bme(word),left,right,left-right,sum(a),sum(b),a[div]-b[div],a[div],b[div]])
 f.close();g.close()
 print(name,'done',round(time.time()-timer,2),flush=True)
if __name__=='__main__':
 print(platform.platform(),platform.python_version(),torch.__version__,transformers.__version__,tokenizers.__version__,torch.get_num_threads(),flush=True)
 for name in sys.argv[1:]:run(name);gc.collect()
