import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
import json,re,hashlib,urllib.request,yaml,numpy as np
from scipy import sparse
sources={
"glove.zip":["https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip","6471382cdd837544bf3ac72497a38715e845897d265b2b424b4761832009c837"],
"brown.zip":["https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/brown.zip","9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6"],
"wn.zip":["https://codeload.github.com/globalwordnet/english-wordnet/zip/31eff7383c1e4e23e795047ee6ffa5299cc21155","923ad1305329d456c8c7e33c58055e18067ae61e05a6d93d5ed5bbabdd406d4f"]}
for name,(url,digest) in sources.items():
    if not Path(name).exists(): urllib.request.urlretrieve(url,name)
    with open(name,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest: raise ValueError(name)
data=json.load(open('inputs.json'))
data['sources']=sources
words=data['words'].split()
def tokens(s): return re.findall('[a-z]+',s.lower())
queries=list(dict.fromkeys(words+[s for label,a,b in data['tests'] for s in [a,b]+([label] if '\n' in a else [])]))
targets=sorted(set(t for q in queries for t in tokens(q)))
freq=Counter()
counts=defaultdict(Counter)
brown=ZipFile('brown.zip')
files=sorted(n for n in brown.namelist() if re.fullmatch('brown/c[a-z][0-9]{2}',n))
assert len(files)==500
for filename in files:
    for line in brown.read(filename).decode('ascii').splitlines():
        sentence=[t.rsplit('/',1)[0].lower() for t in line.split()]
        sentence=[t for t in sentence if re.fullmatch('[a-z]+',t)]
        freq.update(sentence)
        for i,w in enumerate(sentence):
            counts[w].update(sentence[max(i-2,0):i]+sentence[i+1:i+3])
print('Brown',sum(freq.values()),{w:freq[w] for w in targets if freq[w]<10},flush=True)
vocab=[]
G=np.empty((400000,50))
with ZipFile('glove.zip').open('glove.6B.50d.txt') as lines:
    for i,line in enumerate(lines):
        name,row=line.decode().split(' ',1)
        if name=="<unk>": continue
        vocab.append(name)
        G[i]=np.fromstring(row,sep=' ')
idx={w:i for i,w in enumerate(vocab)}
assert len(idx)==400000
raw={w:G[idx[w]].tolist() for w in targets}
G/=np.linalg.norm(G,axis=1)[:,None]
common=sorted(w for w in freq if freq[w]>=10 and w in idx)
rows=sorted(set(common+targets))
cols=sorted(freq)
ci={w:i for i,w in enumerate(cols)}
ri={w:i for i,w in enumerate(rows)}
rr,cc,vv=zip(*((ri[w],ci[c],n) for w in rows for c,n in counts[w].items()))
M=sparse.csr_matrix((np.array(vv,float),(rr,cc)),shape=(len(rows),len(cols)))
drop=sorted(freq,key=lambda w:(-freq[w],w))[:20]
data.update(size=len(common),drop=drop,total=sum(freq.values()),results={},pairs_out={})
def unit(m):
    norms=np.sqrt(m.multiply(m).sum(axis=1)).A1 if sparse.issparse(m) else np.linalg.norm(m,axis=1)
    return sparse.diags(1/np.where(norms,norms,1))@m
def run(label,m,index,candidates):
    selected=np.array([index[w] for w in candidates])
    matrix=m[selected]
    query=unit(np.vstack([np.asarray(m[[index[t] for t in tokens(q)]].sum(axis=0)).ravel() for q in queries]))
    scores=matrix@query.T
    for i,q in enumerate(queries):
        col=scores[:,i]
        for t in tokens(q): col[selected==index[t]]=-np.inf
        top=np.argsort(-col,kind='stable')[:8]
        data['results'].setdefault(q,{'tokens':tokens(q)})[label]=[[candidates[j],float(col[j])] for j in top if np.isfinite(col[j])]
    for a,b in data['pairs']+[test[1:] for test in data['tests']]:
        x,y=query[queries.index(a)],query[queries.index(b)]
        score=float(x@y)
        rank=None
        if b in common:
            column=scores[:,queries.index(a)]
            rank=int(1+(column>column[candidates.index(b)]).sum())
        data['pairs_out'].setdefault(a+'|'+b,{})[label]=[score,rank,float(abs(x-y).max())]
run('full',G,idx,vocab)
run('matched',G,idx,common)
run('counts',unit(M),ri,common)
run('trim',unit(M@sparse.diags([float(c not in drop) for c in cols])),ri,common)
needed=set(targets)
for result in data['results'].values():
    for key in ['full','matched','counts','trim']:
        needed.update(w for w,s in result[key])
data['vectors']={w:(raw[w] if w in raw else G[idx[w]].tolist()) for w in sorted(needed)}
data['raw']=targets
data['counts']={w:counts[w] for w in sorted(needed)}
data['freq']={w:freq[w] for w in sorted(needed)}
print('vectors done',flush=True)
archive=ZipFile('wn.zip')
synsets={}
entries={}
for f in archive.namelist():
    if not f.endswith('.yaml') or '/src/yaml/' not in f: continue
    content=archive.read(f).decode()
    if '/entries-' in f:
        for w,block in re.findall(r'^([a-z]+):\n((?: .*(?:\n|$))+)',content,re.M):
            if w in words:
                entries[w]=[s for pos in yaml.load(block,Loader=yaml.CSafeLoader).values() for s in pos['sense']]
    else:
        synsets.update(re.findall(r'^(\d{8}-[anvrs]):\n((?: .*(?:\n|$))+)',content,re.M))
nodes={}
def visit(k,depth):
    s=yaml.load(synsets[k],Loader=yaml.CSafeLoader)
    nodes[k]={key:s[key] for key in ['members','definition','hypernym','similar','attribute'] if key in s}
    if depth:
        for j in s.get('hypernym',[]): visit(j,depth-1)
for w in words:
    for s in entries[w]: visit(s['synset'],2)
data.update(entries=entries,nodes=nodes)
def edges(text):
    t=tokens(text)
    return Counter(a+' → '+b for a,b in zip(t,t[1:]))
for label,a,b in data['tests']:
    x,y=edges(a),edges(b)
    data['pairs_out'][a+'|'+b]['order']=[x,y,sum(x[t]*y[t] for t in x)/(sum(n*n for n in x.values())*sum(n*n for n in y.values()))**.5]
result=json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
Path('results.json').write_text(result)
if Path('template.html').exists():
    Path('Meaning-Lab.html').write_text(Path('template.html').read_text().replace('@@DATA@@',result.replace('</','<\\/')))
if Path('template.html').exists():
    html=Path('Meaning-Lab.html')
    html.write_text(html.read_text().replace('@@LICENSE@@',Path('OEWN-license.md').read_text().replace('&','&amp;').replace('<','&lt;')))
