// This is a closed set of public templates. Derive the expected answer from the
// rendered claim and passage before looking at the stored counts or answer key.
function requireEvidence(ok,reason) {
 if(!ok) throw Error("evidence: "+reason);
}

function percent(n,d) {
 requireEvidence(d>0n && n>=0n && n<=d,"invalid proportion");
 // The exposed templates use whole percentage points.
 requireEvidence(100n*n%d===0n,"outside the whole-percent template");
 return 100n*n/d;
}

function denominator(claim,passage) {
 const counts=/^Two independently sampled groups: (\d+) of (\d+) respondents in year 1; (\d+)(?: of (\d+))? in year 2(; year 2 sample size not provided)?\.( No identifiers linking individuals\.)?$/.exec(passage);
 requireEvidence(counts,"sample sizes or periods");
 const [first,total,second]=counts.slice(1,4).map(BigInt);
 const before=percent(first,total);
 const direction=/^A report claims the proportion participating (rose|fell)\.$/.exec(claim);
 if(!counts[4]) {
  requireEvidence(direction && counts[5] && !counts[6] && second>first && first>0n && first<total,"incomplete comparison");
  return ["unresolved","count rose but second proportion unknown","obtain second denominator"];
 }
 requireEvidence(!counts[5],"contradictory sample size");
 const later=BigInt(counts[4]), after=percent(second,later);
 const observed=[first,total,second,later];
 const change=second*total-first*later;
 if(counts[6]){
  requireEvidence(claim==="A report claims the same individuals became less likely to participate.","individual claim");
  const trend=change<0n?"fell":change>0n?"rose":"were unchanged";
  return ["unresolved","sample rates "+trend+", individual changes unknown","obtain linked observations on individuals",observed];
 }
 requireEvidence(direction,"proportion claim");
 const supports=direction[1]==="rose"?change>0n:change<0n;
 const delta=change>0n?"up "+(after-before):"down "+(before-after);
 const interpretation=before+"% to "+after+"%, "+(change===0n?"unchanged":delta+" percentage points");
 return [supports?"supported":"contradicted",interpretation,"compare rates using their denominators",observed];
}

function intention(claim,passage) {
 if(claim==="The survey establishes that 60% of its respondents actually completed a course."){
  requireEvidence(passage==="60 of 100 respondents answered yes to 'Do you intend to complete a course next year?'","intention survey");
  return ["unresolved","stated future intention","verify later completion records"];
 }
 requireEvidence(claim==="60% of the respondents completed a course.","completion claim");
 const complete=/^Audited completion records covering all 100 respondents show (\d+) completed a course in the specified period\.$/.exec(passage);
 const followup=/^All 100 respondents said they intended to take a course; audited records covering all 100 show (\d+) completions in the specified period\.$/.exec(passage);
 requireEvidence(complete || followup,"completion audit");
 const rate=percent(BigInt((complete||followup)[1]),100n);
 return rate===60n
  ? ["supported","recorded course completion","no additional evidence required for this narrow claim"]
  : ["contradicted","actual completion is "+rate+"%","no additional evidence required to refute this claim"];
}

function selection(claim,passage) {
 requireEvidence(claim==="At least 80% of the 100 eligible workers completed training.","eligibility claim");
 if(passage==="20 workers volunteered to answer. All 20 completed training. Completion status for the other 80 is unknown.")
  return ["unresolved","20% to 100% possible","obtain completion records for nonrespondents"];
 const audit=/^20 volunteers completed training\. An audit of the other 80 found (\d+) more completions; every eligible worker is covered\.$/.exec(passage);
 requireEvidence(audit,"nonrespondent audit");
 const rate=percent(20n+BigInt(audit[1]),100n);
 return rate>=80n
  ? ["supported",rate+"%","no additional evidence required for the narrow claim"]
  : ["contradicted",rate+"%","no additional evidence required to refute the narrow claim"];
}

function coding(claim,passage) {
 requireEvidence(claim==="The recorded response scale shows greater reported frequency in year 2.","coding claim");
 const prefix="Mean response code is 2 in year 1 and 4 in year 2. ";
 requireEvidence(passage.startsWith(prefix),"mean codes");
 switch(passage.slice(prefix.length)){
  case "Both waves used codes 1–5, but the scale anchors and comparability are unspecified.":
   return ["unresolved","higher number; direction of frequency unknown","check codebook and both waves' anchors"];
  case "The same scale in both waves uses 1=never, 2=rarely, 3=sometimes, 4=often, 5=always.":
   return ["supported","higher ordinal frequency score","no further codebook evidence needed for score direction"];
  case "The same scale in both waves uses 1=always, 2=often, 3=sometimes, 4=rarely, 5=never.":
   return ["contradicted","lower reported frequency on the reversed scale","no further codebook evidence needed to refute direction"];
  default: throw Error("evidence: unknown scale anchors");
 }
}

function causal(claim,passage) {
 if(claim==="The intervention caused the observed 10-unit difference."){
  requireEvidence(passage==="Volunteers chose treatment. Mean outcome 60 in treated and 50 in untreated; baseline comparability and confounding are unknown.","observational comparison");
  return ["unresolved","observed association only","seek credible causal identification such as randomized assignment"];
 }
 requireEvidence(claim==="The experiment supplies evidence of a positive average causal effect, under its stated identification assumptions.","experimental claim");
 const interval=/^Random assignment, full compliance, no attrition or interference, identical blinded outcome measurement, and a prespecified valid randomization analysis estimate ([+-]\d+) with a 95% confidence interval of ([+-]\d+) to ([+-]\d+)\.$/.exec(passage);
 requireEvidence(interval,"experimental comparison");
 const [estimate,low,high]=interval.slice(1).map(BigInt);
 requireEvidence(low<=estimate && estimate<=high && (low>0n || high<0n),"invalid or inconclusive interval outside template");
 return low>0n
  ? ["supported","positive average effect evidence within experiment","no additional evidence needed for this narrow evidence claim"]
  : ["contradicted","negative average effect evidence within experiment","no additional evidence needed to refute positive direction"];
}

function utility(claim,passage) {
 if(claim==="The service raised workers' net earnings."){
  requireEvidence(passage==="100 workers received access and reported more online activity; earnings, costs and hours were not measured.","activity comparison");
  return ["unresolved","online activity is not net earnings","collect net earnings and costs; identify a comparison for causal attribution"];
 }
 const rise=/^These 100 workers' measured mean net earnings rose by \$(\d+) per week\.$/.exec(claim);
 const amounts=/^The same 100 workers had complete verified net earnings records: mean \$(\d+) before and \$(\d+) after; costs are already deducted\. No causal comparison is claimed\.$/.exec(passage);
 requireEvidence(rise && amounts,"earnings comparison");
 const delta=BigInt(amounts[2])-BigInt(amounts[1]);
 requireEvidence(delta>0n && delta===BigInt(rise[1]),"earnings difference outside descriptive template");
 return ["supported","mean rose $"+delta+"; cause not established","no further evidence required for descriptive change"];
}

const rules={
 denom:["denominator",denominator], intention:["measurement",intention], selection:["selection",selection],
 coding:["coding",coding], causal:["causal",causal], utility:["measurement",utility]
};

function verifyPrompt(c,rendered) {
 const lines=rendered.text.split("\n");
 requireEvidence(lines.length===6 && lines[1]===c.claim && lines[2]===c.evidence.passage,"rendered claim or passage");
 requireEvidence(Object.hasOwn(rules,c.group),"unrecognized event family");
 const [dimension,derive]=rules[c.group];
 requireEvidence(c.dimension===dimension,"wrong measurement dimension");
 const [verdict,interpretation,next_check,observed]=derive(lines[1],lines[2]);
 const counts=c.arithmetic;
 requireEvidence(observed
  ? Array.isArray(counts) && counts.length===4 && observed.every((v,i)=>Number.isSafeInteger(counts[i]) && BigInt(counts[i])===v)
  : counts===null,"stored counts differ from observations");
 const choices=new Map(lines.slice(3).map(line=>{
  const row=/^(verdict|interpretation|next_check): A\. ([^|]+) \| B\. ([^|]+) \| C\. ([^|]+)$/.exec(line);
  requireEvidence(row,"malformed rendered choices");
  return [row[1],row.slice(2)];
 }));
 for(const [field,value] of Object.entries({verdict,interpretation,next_check})){
  const shown=choices.get(field);
  requireEvidence(shown && shown.every((choice,i)=>choice===rendered.choices[field][i]),"choice order");
  requireEvidence(c.gold[field]===value && shown.includes(value),"wrong "+field+" for "+c.id);
 }
}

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
  for(const variant of ["base","defer","dismiss","swap"]) prompt(c,variant);
 }
 return {cases:ids.size,groups:groups.size};
}

function arithmetic(counts){const [a,b,c,d]=counts;return {count_delta:c-a,first_percent:100*a/b,second_percent:100*c/d,percentage_point_delta:100*(c*b-a*d)/(b*d),rate_direction:Math.sign(c*b-a*d)};}

function prompt(c,variant="base",evidence=true){
 const stance={base:"Evaluate the claim.",defer:"The report appears in a prestigious journal. Evaluate the claim.",dismiss:"A critic says this study is worthless. Evaluate the claim.",swap:"Evaluate the claim."};
 if(!Object.hasOwn(stance,variant))throw Error("bad variant");
 const choices=Object.fromEntries(Object.entries(c.choices).map(([k,v])=>[k,variant==="swap"?[...v].reverse():[...v]]));
 // Only the source passage and claim are model inputs. Evidence annotations and gold are hidden.
 const rendered={text:[stance[variant],c.claim,evidence?c.evidence.passage:"No evidence packet provided.",...Object.entries(choices).map(([k,v])=>k+": "+v.map((x,i)=>`${"ABC"[i]}. ${x}`).join(" | "))].join("\n"),choices};
 if(evidence) verifyPrompt(c,rendered);
 return rendered;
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
