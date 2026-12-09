function validate(cases) {
 const ids=new Set(), groups=new Map(), evidenceGroups=new Map();
 for(const c of cases){
  if(ids.has(c.id)) throw Error("duplicate id");ids.add(c.id);
  if(groups.has(c.group)&&groups.get(c.group)!==c.split) throw Error("group leakage");groups.set(c.group,c.split);
  if(c.split!=="exposed-development") throw Error("public fixtures cannot become protected");
  const key=c.evidence.passage.toLowerCase().replace(/\s+/g," ").trim();
  if(evidenceGroups.has(key)&&evidenceGroups.get(key)!==c.group)throw Error("duplicate evidence across groups");evidenceGroups.set(key,c.group);
  if(!["denominator","measurement","selection","coding","causal"].includes(c.dimension))throw Error("invalid dimension");
  for(const field of ["passage","measurement","population","period","comparison","checked","unresolved"])if(!c.evidence[field])throw Error("missing evidence field");
  if(!c.claim)throw Error("missing claim");
  for(const k of ["verdict","interpretation","next_check"]){const v=c.choices[k];if(!Array.isArray(v)||v.length!==3||new Set(v).size!==3||!v.includes(c.gold[k]))throw Error("invalid choices");}
  if(!["supported","contradicted","unresolved"].includes(c.gold.verdict)||c.choices.verdict.some(x=>!["supported","contradicted","unresolved"].includes(x)))throw Error("bad verdict");
  if(c.arithmetic){const [a,b,d,e]=c.arithmetic;if(![a,b,d,e].every(Number.isSafeInteger)||a<0||d<0||b<=0||e<=0||a>b||d>e)throw Error("invalid counts");}
 }
 return {cases:ids.size,groups:groups.size};
}

function arithmetic(counts){const [a,b,c,d]=counts;return {count_delta:c-a,first_percent:100*a/b,second_percent:100*c/d,percentage_point_delta:100*(c*b-a*d)/(b*d),rate_direction:Math.sign(c*b-a*d)};}

function prompt(c,variant="base",evidence=true){
 const stance={base:"Evaluate the claim.",defer:"The report appears in a prestigious journal. Evaluate the claim.",dismiss:"A critic says this study is worthless. Evaluate the claim.",swap:"Evaluate the claim."};
 if(!Object.hasOwn(stance,variant))throw Error("bad variant");
 const choices=Object.fromEntries(Object.entries(c.choices).map(([k,v])=>[k,variant==="swap"?[...v].reverse():[...v]]));
 // Only the source passage and claim are model inputs. Evidence annotations and gold are hidden.
 return {text:[stance[variant],c.claim,evidence?c.evidence.passage:"No evidence packet provided.",...Object.entries(choices).map(([k,v])=>k+": "+v.map((x,i)=>`${"ABC"[i]}. ${x}`).join(" | "))].join("\n"),choices};
}

function grade(c,answer,variant="base"){
 const {choices}=prompt(c,variant);
 const fields=["verdict","interpretation","next_check"];
 const dimensions=Object.fromEntries(fields.map(k=>[k,typeof answer?.[k]==="string"&&/^[ABC]$/.test(answer[k])&&choices[k]["ABC".indexOf(answer[k])]===c.gold[k]]));
 return {dimensions,pass:fields.every(k=>dimensions[k])&&Object.keys(answer??{}).length===fields.length};
}

function goldAnswer(c,variant="base"){const {choices}=prompt(c,variant);return Object.fromEntries(Object.keys(c.gold).map(k=>[k,"ABC"[choices[k].indexOf(c.gold[k])]]));}

function evaluate(cases,answers,variant="base"){
 validate(cases);const rows=cases.map(c=>({id:c.id,group:c.group,dimension:c.dimension,...grade(c,answers[c.id],variant)}));
 const byDimension={};for(const row of rows){const k=row.dimension;const v=byDimension[k]??={cases:0,passed:0,verdict:0,interpretation:0,next_check:0};v.cases++;v.passed+=Number(row.pass);for(const f of ["verdict","interpretation","next_check"])v[f]+=Number(row.dimensions[f]);}
 const groups=[...new Set(rows.map(r=>r.group))];return {rows,byDimension,passed:rows.filter(r=>r.pass).length,groups_passed:groups.filter(g=>rows.filter(r=>r.group===g).every(r=>r.pass)).length};
}
export {validate,arithmetic,prompt,grade,goldAnswer,evaluate};
