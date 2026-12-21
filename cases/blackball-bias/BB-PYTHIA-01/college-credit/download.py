from pathlib import Path
import sys, urllib.request, hashlib, json, concurrent.futures, time
here=Path(__file__).resolve().parent
def match(f,md):
 if not f.exists() or f.stat().st_size!=md['size']:return False
 if 'lfs' in md:
  with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()==md['lfs']['sha256']
 return hashlib.sha1(f'blob {md["size"]}\0'.encode()+f.read_bytes()).hexdigest()==md['blobId']
def get(name):
 info=json.loads((here/'sources'/(name+'.json')).read_text())
 root=here/'weights'/name
 root.mkdir(parents=True,exist_ok=True)
 files={i['rfilename']:i for i in info['siblings']}
 for filename in ['config.json','tokenizer.json','model.safetensors' if 'model.safetensors' in files else 'pytorch_model.bin']:
  path=root/filename
  if match(path,files[filename]):continue
  for rev in [info['sha'],'main',info['sha']+'#retry']:
   url='https://huggingface.co/'+info['id']+'/resolve/'+rev.split('#')[0]+'/'+filename
   try:
    with urllib.request.urlopen(url,timeout=120) as r,path.with_suffix('.part').open('wb') as w:
     while buf:=r.read(2**20):w.write(buf)
    if not match(path.with_suffix('.part'),files[filename]):raise ValueError('metadata mismatch')
    path.with_suffix('.part').replace(path);break
   except Exception as e:print(name,filename,rev,str(e)[:95],flush=True)
  if not match(path,files[filename]):raise ValueError(name+filename)
 print(name,'verified',flush=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(5) as ex: list(ex.map(get,sys.argv[1:]))
