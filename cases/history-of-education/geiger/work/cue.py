"""Can the same preference be obtained without any question? Local Pythia checkpoint audit."""
import argparse,csv,sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[4] / "llm/models/history70"
sys.path.insert(0, str(HERE))
from fit import model_args, get_qa, table, scores, lines, torch, digest
from examine import read
from safetensors.torch import load_model
here=HERE
@torch.inference_mode()
def run(a):
    qa,_,checksum=get_qa(a)
    src=lines(a.data/'train.jsonl')
    fresh=read(here/'reword.tsv')
    reject=read(here/'negatives.tsv')
    assert [x['id'] for x in src]==[x['id'] for x in fresh]==[x['id'] for x in reject]
    a.out.mkdir(parents=True,exist_ok=False)
    rows=read(a.run/'states.tsv')
    for st in (rows[0],rows[-1]):
        if st['epoch']!='0':
            f=a.save/('p'+st['epoch']+'.safetensors')
            assert digest(f)==st['file']
            load_model(qa.m,str(f))
        assert checksum(qa.m)==st['state']
        rec=[]
        for i in range(0,len(src),2):
            # Counterbalance on the same two answers. Swapping the question should reverse the ranking.
            pair=src[i:i+2]
            ex=[]
            for idx,case in enumerate(pair):
                bad=reject[i+idx]['rejected']
                for cond,q in [('empty',''),('seen',case['prompt']),('fresh',fresh[i+idx]['prompt'])]:
                    for c in (case['completion'],bad,pair[1-idx]['completion']):
                        ex.append(qa.pair(q,c))
            result=torch.cat([scores(qa,ex[k:k+6]) for k in range(0,18,6)]).view(2,3,3).tolist()
            for j,case in enumerate(pair):
                for cond,(right,foil,other) in zip(('empty','seen','fresh'),result[j],strict=True):
                    rec.append([st['epoch'],case['id'],pair[1-j]['id'],cond,right,foil,other])
        table(a.out/('p'+st['epoch']+'.tsv'),'pass id neighbor prompt target false neighbor_target',rec)
        print('completed',st['epoch'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    model_args(p)
    for k in ['data','save','run']:p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
