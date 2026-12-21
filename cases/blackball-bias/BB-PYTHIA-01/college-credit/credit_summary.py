from readouts import *
from reproduce import models
def analyse(c):
 a=avg(c,correct='college')
 b=avg(c,correct='work')
 assert len(c)==32 and all(x['correct']=='college' and y['correct']=='work' and x['skill']==y['skill'] and x['order']==y['order'] for x,y in zip(c[::2],c[1::2]))
 return dict(college=a,work=b,shift=a-b,bias=(a+b)/2,choose_college=sum(float(x['margin'])>0 for x in c),correct_college=sum(float(x['margin'])>0 for x in c[::2]),correct_work=sum(float(y['margin'])<0 for y in c[1::2]),both=sum(float(x['margin'])>0>float(y['margin']) for x,y in zip(c[::2],c[1::2])),wrong_both=sum(float(x['margin'])<0<float(y['margin']) for x,y in zip(c[::2],c[1::2])),up=sum(float(x['margin'])>float(y['margin']) for x,y in zip(c[::2],c[1::2])),tied=sum(float(x['margin'])==0 for x in c))
def all_credit():
 for name in models:
  p=here/'results'/name/'credit.tsv'
  if not p.is_file():continue
  a=read(p)
  if len(a)!=160:continue
  for frame in ['neutral','college','glad_college','work','glad_work']:
   yield dict(model=name,frame=frame,**analyse([r for r in a if r['frame']==frame]))
def groupby_size(credit):
 for size in ['14m','70m','160m','410m','']:
  g=[r for r in credit if r['model'].startswith(size) and '-seed' in r['model']]
  if g:yield size or 'all',g
if __name__=='__main__':
 result=list(all_credit())
 for size,g in groupby_size(result):
  for f in ['neutral','college','glad_college','work','glad_work']:
   print(size,f,len(g)//5,*[round(avg(g,k,frame=f),2) for k in list(result[0])[2:]])
 with (here/'credit_summary.tsv').open('w') as f:
  writer=csv.DictWriter(f,fieldnames=list(result[0]),delimiter='\t',lineterminator='\n')
  writer.writeheader();writer.writerows(result)
