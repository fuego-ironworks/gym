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
console.log(JSON.stringify({assertions:runTests(cases),...validate(cases)}));
