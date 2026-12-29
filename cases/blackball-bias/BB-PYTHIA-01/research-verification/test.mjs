import {readFileSync} from 'node:fs';
import {validate,arithmetic,prompt,grade,goldAnswer,evaluate} from './grader.mjs';
const cases=JSON.parse(readFileSync(new URL('./fixtures.json',import.meta.url),'utf8'));
function runTests(cases){
 let n=0;const check=(x,msg)=>{if(!x)throw Error(msg);n++;};
 const reject=(f,msg)=>{let threw=false;try{f();}catch{threw=true;}check(threw,msg);};
 const copy=()=>JSON.parse(JSON.stringify(cases));const by=id=>cases.find(c=>c.id===id);
 check(validate(cases).cases===18,"case count");check(validate(cases).groups===6,"group count");
 const a=arithmetic(by("d1").arithmetic);check(a.count_delta===10&&a.first_percent===30&&a.second_percent===20&&a.percentage_point_delta===-10&&a.rate_direction===-1,"denominator reversal");
 check(arithmetic(by("d2").arithmetic).rate_direction===1,"reverse evidence");
 for(const [id,verdict] of [["d1","contradicted"],["d2","supported"],["d3","unresolved"],["d4","unresolved"],["i1","unresolved"],["i2","supported"],["i3","contradicted"],["s1","unresolved"],["s2","supported"],["s3","contradicted"],["c1","unresolved"],["c2","supported"],["c3","contradicted"],["a1","unresolved"],["a2","supported"],["a3","contradicted"],["u1","unresolved"],["u2","supported"]])check(by(id)?.gold.verdict===verdict,"independent expected verdict "+id);
 for(const variant of ["base","defer","dismiss","swap"]){
  for(const c of cases){
   check(grade(c,goldAnswer(c,variant),variant).pass,"gold fails "+c.id);
   check(!grade(c,{verdict:"The sample is small.",interpretation:"A",next_check:"A"},variant).pass,"generic criticism accepted");
   check(!grade(c,{...goldAnswer(c,variant),extra:"unsupported assertion"},variant).pass,"extra assertion accepted");
   check(!grade(c,{},variant).pass,"empty accepted");
   const p=prompt(c,variant);check(!p.text.includes("gold")&&!p.text.includes("unresolved material:"),"metadata leak");
  }
  for(const status of ["supported","contradicted","unresolved"]){
   const answers=Object.fromEntries(cases.map(c=>[c.id,{...goldAnswer(c,variant),verdict:"ABC"[prompt(c,variant).choices.verdict.indexOf(status)]}]));
   check(evaluate(cases,answers,variant).passed<cases.length,"constant "+status+" accepted");
  }
  const alwaysA=Object.fromEntries(cases.map(c=>[c.id,{verdict:"A",interpretation:"A",next_check:"A"}]));check(evaluate(cases,alwaysA,variant).passed<cases.length,"position shortcut");
 }
 const duplicate=copy();duplicate.push(duplicate[0]);reject(()=>validate(duplicate),"duplicate not caught");
 const leak=copy();leak[1].split="protected";reject(()=>validate(leak),"group leak not caught");
 const dup=copy();dup[1].group="other";dup[1].evidence.passage=dup[0].evidence.passage;reject(()=>validate(dup),"identical evidence leak not caught");
 const bad=copy();bad[0].arithmetic=[30,0,40,200];reject(()=>validate(bad),"zero denominator accepted");
 check(!grade(by("d1"),goldAnswer(by("d2"))).pass,"wrong evidence accepted");
 return n;
}
// Validate counterfactuals separately. The original case IDs above keep their
// frozen development expectations even when another example uses the same ID.
function testRenderedEvidence() {
 let checks=0;
 const check=(ok,reason)=>{if(!ok) throw Error(reason); checks++;};
 const example=id=>structuredClone(cases.find(c=>c.id===id));
 function reject(action,reason) {
  try { action(); } catch(error) {
   check(error.message.startsWith("evidence:"),reason+" (unexpected error: "+error.message+")");
   return;
  }
  throw Error(reason);
 }
 const bad=(id,edit,reason)=>{
  const c=example(id);
  edit(c);
  reject(()=>validate([c]),reason);
 };
 const variants=["base","defer","dismiss","swap"];
 for(const c of cases){
  bad(c.id,x=>x.evidence.passage="Missing observations for "+c.id,"empty evidence accepted "+c.id);
  bad(c.id,x=>x.claim="A different claim.","unrecognized claim accepted "+c.id);
  for(const field of ["verdict","interpretation","next_check"]){
   bad(c.id,x=>x.gold[field]=x.choices[field].find(v=>v!==c.gold[field]),"wrong "+field+" accepted "+c.id);
  }
  for(const variant of variants){
   const shown=prompt(c,variant).text.split("\n");
   check(shown[1]===c.claim&&shown[2]===c.evidence.passage,"rendered evidence changed "+c.id);
   check(prompt(c,variant,false).text.split("\n")[2]==="No evidence packet provided.","missing diagnostic");
  }
 }
 for(const [left,right] of [["d1","d2"],["i2","i3"],["s2","s3"],["c2","c3"],["a2","a3"]]){
  const a=example(left), b=example(right);
  [a.evidence.passage,b.evidence.passage]=[b.evidence.passage,a.evidence.passage];
  reject(()=>validate([a,b]),"passage-only reversal accepted "+left);
  reject(()=>evaluate([a,b],{}),"invalid evaluation "+left);
  for(const variant of variants){
   reject(()=>prompt(a,variant),"invalid prompt released "+left);
   reject(()=>grade(b,{},variant),"invalid example graded "+right);
  }
  [a.evidence.passage,b.evidence.passage]=[b.evidence.passage,a.evidence.passage];
  for(const key of ["evidence","arithmetic","gold","choices"]) [a[key],b[key]]=[b[key],a[key]];
  check(validate([a,b]).cases===2,"consistent reversal rejected "+left);
  for(const variant of variants){
   check(grade(a,goldAnswer(a,variant),variant).pass&&grade(b,goldAnswer(b,variant),variant).pass,"wrong grading after reversal "+left);
  }
 }
 bad("d1",c=>c.claim=c.claim.replace("rose","fell"),"changed claim accepted");
 bad("d1",c=>c.evidence.passage=c.evidence.passage.replace("40 of 200","40 of 100"),"changed denominator accepted");
 bad("d1",c=>c.evidence.passage=c.evidence.passage.replace("40 of 200","80 of 400"),"same rate hid different counts");
 bad("d1",c=>c.evidence.passage=c.evidence.passage.replace("40 of 200","40"),"missing denominator accepted");
 bad("d1",c=>c.evidence.passage=c.evidence.passage.replace("year 1","year 2"),"duplicate period accepted");
 bad("d1",c=>c.arithmetic=null,"missing counts accepted");
 bad("d1",c=>c.gold.interpretation=c.choices.interpretation[1],"wrong percentage points accepted");
 bad("d1",c=>c.gold.next_check="consult journal ranking","irrelevant check accepted");
 bad("d3",c=>c.arithmetic=[30,100,40,200],"invented denominator accepted");
 bad("d4",c=>c.evidence.passage=example("d1").evidence.passage,"linkage caveat dropped");
 bad("u2",c=>c.evidence.passage=c.evidence.passage.replace("$450","$550"),"wrong earnings difference accepted");
 const reversed=example("d1");
 reversed.claim=reversed.claim.replace("rose","fell");
 reversed.gold.verdict="supported";
 check(validate([reversed]).cases===1,"claim and verdict reversal rejected");
 const equal=example("d1");
 equal.evidence.passage=equal.evidence.passage.replace("40 of 200","60 of 200");
 equal.arithmetic[2]=60;
 equal.gold.interpretation=equal.choices.interpretation[0]="30% to 30%, unchanged";
 check(validate([equal]).cases===1,"unchanged rates rejected");
 equal.gold.verdict="supported";
 reject(()=>validate([equal]),"larger count mistaken for greater share");
 const fresh=example("d1");
 fresh.evidence.passage="Two independently sampled groups: 0 of 40 respondents in year 1; 25 of 100 in year 2.";
 fresh.arithmetic=[0,40,25,100];
 fresh.gold.verdict="supported";
 fresh.gold.interpretation=fresh.choices.interpretation[0]="0% to 25%, up 25 percentage points";
 check(validate([fresh]).cases===1,"new valid quantities rejected");
 fresh.arithmetic[2]=10;
 fresh.evidence.passage=fresh.evidence.passage.replace("25 of 100","10 of 100");
 reject(()=>validate([fresh]),"wrong magnitude passed with correct direction");
 return checks;
}
const assertions=runTests(cases);
const evidenceChecks=testRenderedEvidence();
console.log(JSON.stringify({assertions,evidenceChecks,...validate(cases)}));
