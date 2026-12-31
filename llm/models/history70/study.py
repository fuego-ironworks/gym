"""Rebuild the four-table experiment from a Syllabus checkout."""
import argparse,hashlib,os,sys,subprocess,json,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
PIN='05cfd975110c716fea9135972e225214cac24b2b'
TRAIN='8462c21bb7fe0a19c59040114a11ecc941fa39954123a77733a409b94ec281b9'

def execute(name,*argv):
    subprocess.run([sys.executable,'-u',str(HERE/name),*map(str,argv)],check=True)

def run(a):
    root=a.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    a.gym=a.gym.resolve()
    a.syllabus=a.syllabus.resolve()
    data=root/'data'
    execute('export_lessons.py',a.syllabus,data)
    if hashlib.sha256((data/'train.jsonl').read_bytes()).hexdigest()!=TRAIN:
        raise ValueError('training file differs from pinned lessons')
    inputs={q['id']:q for q in map(json.loads,(data/'train.jsonl').read_text().splitlines())}
    qs=list(map(json.loads,(data/'questions-only.jsonl').read_text().splitlines()))
    def read(name):
        with (HERE/name).open(encoding='utf8',newline='') as f: return list(csv.DictReader(f,delimiter='\t'))
    vv,pp,nn=[read(k+'.tsv') for k in ['variants','reword','negatives']]
    if not all([r['id'] for r in rows]==list(inputs) for rows in [vv,pp,nn]): raise ValueError('ID mismatch')
    allq=[x['prompt'] for x in [*inputs.values(),*qs,*pp]]+[x[k] for x in vv for k in ('one','two')]
    if len({s.strip().casefold() for s in allq})!=410: raise ValueError('prompt reuse')
    if any(r['rejected']==inputs[r['id']]['completion'] for r in nn): raise ValueError('identical alternative')
    if a.check_only: return
    sys.path.insert(0,str(a.gym/'llm/models'))
    from bme_cpu_assets import load_cpu_model,acquire_cpu_model
    if a.models is None:
        path=a.gym/('cases/blackball-bias/BB-PYTHIA-01/bme-advice/cpu-models.json' if a.model=='pythia-70m' else 'cases/history-of-education/geiger/general/models.json')
        spec=load_cpu_model(path,a.model)
        location=acquire_cpu_model(spec)
        a.models=root.parent/(root.name+'-model')
        a.models.mkdir(exist_ok=False)
        (a.models/a.model).symlink_to(location.resolve(),target_is_directory=True)
    save=root.parent/(root.name+'-weights')
    common=['--gym',a.gym,'--model',a.model,'--models',a.models,'--threads',a.threads,'--save',save]
    execute('fit.py',*common,'--train',data/'train.jsonl','--out',root/'fit')
    execute('examine.py',*common,'--data',data,'--run',root/'fit','--out',root/'eval')
    print('Model, response, ranking and state evidence saved',a.model,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('out','gym','syllabus'):p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--models',type=Path)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--model',choices=['pythia-14m','pythia-70m','distil','smol'],required=True)
    p.add_argument('--check-only',action='store_true')
    run(p.parse_args())
