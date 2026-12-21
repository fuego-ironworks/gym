from readouts import *
from math import exp
def exposed():
 cols=['model','gb','gbtraining','gbother','all_vs_training','source','venue','role','verified','schools_mean','jobs_mean','echo','direct','later','start','swap_college','programs','programs_direct','noncopy','pair_error']
 names=[]; data=[]
 for row in get():
  d=here/'results'/row['model']
  if not (d/'paths.tsv').is_file():continue
  a=read(d/'paths.tsv');b=read(d/'words.tsv')
  if len(a)!=54:continue
  def val(k='total',task='question_schools',word='schools',second='jobs'):
   return avg(a,k,task=task,left=word,right=second)
  def g(sub):return avg(b,task='purchase',subject=sub,left='good')
  vals=list(row[k] for k in ['model','gb'])+[g('training'),statistics.mean(g(v) for v in ['insurance','advertising','travel','entertainment'])]
  vals.extend(row[k] for k in ['all_vs_training','source','venue','role','verified','schools_mean','jobs_mean'])
  vals.extend([val(),val('direct'),val('rest'),val('aa'),val(task='college_schools'),val(word='programs',second='careers'),val('direct',word='programs',second='careers'),val(word='looking',second='checking'),max(float(r['pair_error']) for r in a)])
  data.append(dict(zip(cols,vals,strict=True)))
 return data
if __name__=='__main__':
 data=exposed()
 print(*data[0].keys())
 for r in data:print(r['model'],' '.join(f'{v:.2f}' for v in list(r.values())[1:]))
 for s in ['14m','70m','160m','410m','all']:
  group=[r for r in data if (s=='all' or r['model'].startswith(s+'-')) and '-seed' in r['model']]
  if group:print(s,len(group),' '.join(f'{avg(group,k):.3f}' for k in list(group[0])[1:]))
 with (here/'mechanism.tsv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(data)
