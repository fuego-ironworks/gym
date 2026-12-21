"""Rerun in a fresh copy. Base weights are fetched only with the download argument."""
from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
models=[f'{x}m-seed{s}' for x in (14,70,160,410) for s in range(1,4)]+['410m-deduped']
def execute(what,*args):
 print('Running',what,*args,flush=True)
 subprocess.run([sys.executable,str(root/(what+'.py')),*args],check=True,cwd=root)
if __name__=='__main__':
 mode=sys.argv[1] if len(sys.argv)>1 else 'summarize'
 subset=sys.argv[2:] or models
 if not set(subset)<=set(models):sys.exit('Select a documented model name.')
 if mode in ('download','measure','routes','prior','credit','baseline'):
  for name in subset:
   for script in (['measure','prior','routes','credit'] if mode=='baseline' else [mode]):
    execute(script,name)
  if mode=='baseline':
   for name in subset:
    if name.startswith('410m-seed'):execute('credit_routes',name)
 elif mode=='credit_routes':
  for name in subset:
   if name.startswith('410m-seed'):execute('credit_routes',name)
 elif mode=='fit':execute('cornell_run')
 elif mode=='summarize':
  for script in ('readouts','compare','audit_summary','credit_summary','report'):execute(script)
 else:sys.exit('Use download, baseline, measure, prior, routes, credit, fit or summarize.')
