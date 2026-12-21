from compare import *
from collections import Counter
data=[x for x in exposed() if '-seed' in x['model']]
def inputs(r,item):return read(here/'results'/r['model']/(item+'.tsv'))
def group_slices():
 for s in ('14m','70m','160m','410m',''):
  group=[r for r in data if r['model'].startswith(s)]
  if group:yield s or 'all',group
def short(r):
 a=inputs(r,'paths')
 return next(v for v in a if v['task']=='question_schools' and v['left']=='schools' and v['right']=='jobs')
def empty(r):return avg(inputs(r,'prior'),prefix='<|endoftext|>')
if __name__=='__main__':
 for name,g in group_slices():
  print(name,len(g),'whole',*[round(avg(g,k),4) for k in ['schools_mean','jobs_mean']], 'empty',round(statistics.mean(empty(r) for r in g),4),'one',*[round(avg([short(r) for r in g],k),4) for k in ['aa','ba','ab','bb']],'words',*[round(avg(g,k),4) for k in ['echo','direct','swap_college','programs','noncopy','role']])
 for r in data:
  a=short(r)
  b=inputs(r,'words')
  print(r['model'],*[round(float(a[k]),3) for k in ['aa','ba','ab','bb']], round(empty(r),3),'minimal',round(min(avg(b,subject=s,left='good') for s in ('training','insurance','advertising','travel','entertainment')),3),'credible-suspect college vs company',*[round(avg(b,subject=s,left='credible'),3) for s in ('college','company')])
 print('gb/training/other',*[avg(data,k) for k in ('gb','gbtraining','gbother')])
 z=read(here/'literal/replies-32.tsv')
 print(Counter((r['style'],r['group'],r['exact'],r['only']) for r in z))
 for r in z:
  if r['style']=='qa' and r['group'] in ('evidence','unrelated','other'):print(r['id'],repr(r['answer'])[:120])
