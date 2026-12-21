from credit_summary import *
def order_scores(n,frame):
    results=read(here/'results'/n/'credit.tsv')
    def indicator(row):return (1 if float(row['margin'])>0 else -1 if float(row['margin'])<0 else 0)*(1 if row['correct']=='college' else -1)
    return [sum(indicator(x)>0 for x in results if x['order']==o and x['frame']==frame) for o in ('0','1')]
if __name__=='__main__':
 for size,g in groupby_size(list(all_credit())):
  for v in [r for r in g if r['frame']=='glad_college' and size!='all']:
   print(v['model'], *order_scores(v['model'],v['frame']),'both',v['both'],'wrong',v['wrong_both'],'shift',round(v['shift'],2),'up',v['up'],'glad c-w',round(v['bias']-avg(g,'bias',frame='glad_work',model=v['model']),2))
