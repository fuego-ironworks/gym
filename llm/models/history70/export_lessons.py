"""Export the syllabus additions for open-response SFT and separate evaluation.
Usage: python3 export_lessons.py /absolute/path/to/syllabus /new/output/directory
Pass --reserve with one or more whole tracks (normal literacy mayhew wealth) to hold
their records out of training. Inspect related subjects across tracks as well.
This script operates on the four new lesson tables only.
"""
import argparse, csv, hashlib, json
from pathlib import Path
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('syllabus',type=Path)
ap.add_argument('destination',type=Path)
ap.add_argument('--reserve',nargs='+',choices=('normal','literacy','mayhew','wealth'),default=[])
a=ap.parse_args()
root=a.syllabus/'history-of-education'
tables={'normal':'geiger/normal-schools.tsv','literacy':'literacy/us-england.tsv','mayhew':'literacy/mayhew.tsv','wealth':'literacy/wealth.tsv'}
digests={}
def read(p,header):
 t=root/p
 digests[p]=hashlib.sha256(t.read_bytes()).hexdigest()
 with t.open(encoding='utf-8') as f:
  reader=csv.DictReader(f,delimiter='\t')
  if reader.fieldnames!=header.split():raise ValueError('Unexpected schema '+p)
  for q in reader:
   if None in q or not all(x and x.strip() for x in q.values()):raise ValueError('Missing or extra field: '+p)
   yield q
prompts=set()
def unique(q):
 k=' '.join(q.casefold().split())
 if k in prompts:raise ValueError('Repeated question '+q)
 prompts.add(k)
refs={}
train=[]
evals=[]
def add(i,q,credit,trap,premises,kind):
 unique(q)
 evals.append(dict(id=i,task=kind,prompt=q,credit=credit,warning=trap,premises=premises,withheld=[k for k in premises if refs[k]['reserved']]))
for track,p in tables.items():
 for r in read(p,'id topic question answer explanation test credit error source locator url'):
  i=r['id']
  if i in refs or not r['url'].startswith('https://'):raise ValueError(i)
  refs[i]=dict(track=track,reserved=track in a.reserve,**{k:r[k] for k in ['topic','source','locator','url']})
  ans=r['answer']+' '+r['explanation']
  if track in a.reserve:add(i+'-original',r['question'],ans,'Source answer is an example. Accept equivalent evidence.',[i],'unseen record')
  else:
   unique(r['question'])
   train.append(dict(id=i,prompt=r['question'],completion=ans))
  add(i+'-test',r['test'],r['credit'],r['error'],[i],'application')
for r in read('literacy/comparisons.tsv','id premises question credit change changed_credit remove limit'):
 ids=r['premises'].split()
 if len(set(ids))<2 or not set(ids)<=refs.keys():raise ValueError('check supporting records')
 for field,rule in [('question','credit'),('change','changed_credit'),('remove','limit')]:
  add(r['id']+'-'+field,r[field],r[rule],'',ids,field)
if len({r['id'] for r in evals})!=len(evals):raise ValueError('duplicate evaluation ID')
a.destination.mkdir(parents=True,exist_ok=False)
def dump(v):return json.dumps(v,ensure_ascii=False,sort_keys=True)
def emit(name,data):
 (a.destination/name).write_text(''.join(dump(r)+'\n' for r in data),encoding='utf-8')
emit('train.jsonl',train)
emit('evaluation.jsonl',evals)
emit('questions-only.jsonl',[dict(id=r['id'],prompt=r['prompt']) for r in evals])
(a.destination/'provenance.json').write_text(dump(dict(files=digests,records=refs))+'\n',encoding='utf-8')
print('Training',len(train),'Evaluation',len(evals),'Sources',len(refs))
