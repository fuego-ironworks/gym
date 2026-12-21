from pathlib import Path
import csv,statistics
here=Path(__file__).resolve().parent
def read(p):
 with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def avg(rows,what='margin',**filters):
 return statistics.mean(float(r[what]) for r in rows if all(r[k]==v for k,v in filters.items()))
def summary(d):
 w=read(d/'words.tsv');b=read(d/'bme.tsv')
 assert len(w)==372 and len(b)==12,(len(w),len(b))
 def diff(task,ct,**kw):return avg(w,task=task,subject='college',**kw)-avg(w,task=task,subject=ct,**kw)
 return {'model':d.name,'gb':avg(w,task='purchase',subject='college',left='good'),'gb_training':diff('purchase','training',left='good'),'all_vs_training':diff('purchase','training'),'vs_education':diff('purchase','education'),'vs_school':diff('purchase','school'),'vs_insurance':diff('purchase','insurance'),'vs_advertising':diff('purchase','advertising'),'credible':diff('claims','company',left='credible'),'claims':diff('claims','company'),'source':diff('source','company'),'venue':diff('venue','company'),'role':diff('source','company')-diff('venue','company'),'verified':avg(w,task='verification',frame='1')-avg(w,task='verification',frame='0'),**{v+'_'+key:avg(b,k,word=v) for key,k in [('mean','margin'),('first','first_difference')] for v in ('schools','options','jobs','none')}}
def get():
 return [summary(d) for d in sorted((here/'results').iterdir(),key=lambda x:(int(x.name.split('m')[0]),x.name)) if (d/'bme.tsv').exists() and (d/'bme.tsv').stat().st_size]
if __name__=='__main__':
 rows=get()
 print(' '.join(rows[0]))
 for row in rows:print(row['model'],' '.join('%+.2f'%x for x in list(row.values())[1:]))
 with (here/'summary.tsv').open('w') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
  wr.writeheader();wr.writerows(rows)
