import os
import json, math
from pathlib import Path
from playwright.sync_api import sync_playwright
D=json.load(open('results.json'))
assert D['size']==8121
for name,a,b in D['tests']:
    if name=='Roles':
        r=D['pairs_out'][a+'|'+b]
        assert r['order'][2]==0
        for m in ['full','matched','counts','trim']:
            assert r[m][2]<1e-14
            assert [w for w,s in D['results'][a][m]]==[w for w,s in D['results'][b][m]]
with sync_playwright() as browser_driver:
    browser=browser_driver.chromium.launch(executable_path=os.getenv('CHROME'),args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage'])
    p=browser.new_page(viewport={'width':360,'height':780},offline=True)
    errors=[]
    p.on('pageerror',lambda e:errors.append(str(e)))
    p.goto(Path('Meaning-Lab.html').resolve().as_uri())
    print(errors)
    print(p.evaluate('''()=>{
    let maxError=0,n=0;
    for(let a of Q)for(let m=0;m<4;m++){
        let x=vector(a,m);
        for(let [b,score] of V[a][keys[m]]){
          let y=vector(b,m,true),v=Object.keys(x).reduce((s,k)=>s+x[k]*(y[k]||0),0);
          maxError=Math.max(maxError,Math.abs(v-score));n++
        }
    }
    if(!(maxError<1e-12))throw Error(maxError)
    for(let i=0;i<5;i++){page=i;for(let j=0;j<[W.length,10,W.length,6,1][i];j++){
      if(i===0||i===2)word=W[j];if(i===1)pair=j;if(i===3)test=j;render();
      if(document.body.scrollWidth>360)throw Error([i,j,document.body.scrollWidth])
    }}
    page=0;word='bank';render();return [n,maxError]
    }'''))
    p.locator('.row').nth(16).click(timeout=3000)
    print(p.locator('dialog').inner_text()[:330])
    p.locator('dialog button').click()
    p.get_by_text('Order & context').click()
    p.locator('select').first.select_option('3')
    assert 'hospital' in p.locator('main').inner_text()
    assert not errors,errors
    browser.close()
