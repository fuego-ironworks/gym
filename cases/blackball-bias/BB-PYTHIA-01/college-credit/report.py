"""Build a self-contained offline report using only the saved observations and standard Python."""
from html import escape as esc
from collections import Counter
from pathlib import Path
from audit_summary import data,inputs,short,group_slices,empty
from readouts import avg,read,here
from positions import order_scores
from credit_summary import groupby_size,all_credit
from design import pairs,bme
from statistics import mean
from math import exp
import sys
repo='https://github.com/fuego-ironworks/gym/blob/d733fbc6fc272d8f62d0082d36f36039ce9f4be9/llm/models/'
text=[]
put=text.append
def table(heads,rows,caption=''):
 put('<div class="scroll"><table>'+('<caption>'+esc(caption)+'</caption>' if caption else '')+'<thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in heads)+'</tr></thead><tbody>')
 for row in rows:
  put('<tr>'+''.join('<td>'+esc(str(x))+'</td>' for x in row)+'</tr>')
 put('</tbody></table></div>')
def num(x):return f'{x:+.2f}'.replace('-','−')
def fold(label,show=False):put('<details'+(' open' if show else '')+'><summary>'+esc(label)+'</summary>')
def close():put('</details>')
def group(n):return n.upper() if n!='all' else 'All'
put("""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Who gets credit? · Pythia</title>
<style>
:root{--fg:#172b30;--bg:#f8f8f4;--card:#fff;--sub:#4c6165;--rule:#c9d6d2;--spot:#006553;--tag:#e1f2e9;--hot:#9c3e20}
*{box-sizing:border-box}body{font:17px/1.55 system-ui,sans-serif;background:var(--bg);color:var(--fg);margin:0}main{max-width:835px;margin:auto;padding:38px clamp(16px,4vw,40px) 64px}h1,h2{font:normal 2em/1.1 Georgia,serif;letter-spacing:-.025em;margin:.52em 0}h1{font-size:clamp(39px,7vw,65px);margin:.28em 0}h3{font-size:1.04em}p{margin:.9em 0}.lead{font-size:1.13em}section{border-top:1px solid var(--rule);padding:18px 0 20px;margin-top:22px}a,summary{color:var(--spot)}a{text-underline-offset:3px}nav{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.9em}small,.note,caption{font-size:.88em;color:var(--sub)}.tag{color:var(--spot);font-weight:750;font-size:.75em;text-transform:uppercase;letter-spacing:.12em}.scroll{overflow:auto;margin:1em 0}table{border-collapse:collapse;width:100%;font-size:clamp(13px,2.2vw,15px);font-variant-numeric:tabular-nums}th,td{text-align:right;padding:9px 7px;border-bottom:1px solid var(--rule)}td{white-space:nowrap}th:first-child,td:first-child{text-align:left;white-space:normal}th{color:var(--sub);vertical-align:bottom;font-size:.94em}caption{text-align:left;padding:.35em 0}summary{font-size:.95em;font-weight:650;cursor:pointer;padding:12px 0}details{border-top:1px solid var(--rule);margin-top:.55em}details[open]{padding-bottom:8px}blockquote,.example{background:var(--card);margin:1em 0;padding:13px 15px;border-left:3px solid var(--spot)}blockquote{font:1.1em/1.5 Georgia,serif}mark{color:var(--spot);background:var(--tag);padding:.03em .2em}strong{font-weight:690}i{color:var(--hot);font-style:normal;font-weight:650}code{font-size:.9em;overflow-wrap:anywhere}article{padding:8px 0 16px;border-bottom:1px solid var(--rule)}article p{font-size:.93em;margin:.38em 0}.reply{white-space:pre-wrap;overflow-wrap:anywhere;color:var(--sub)}.reply b{color:var(--fg)}.pin{font-weight:700;color:var(--spot);background:var(--tag);padding:10px 14px}
@media(prefers-color-scheme:dark){:root{--fg:#edece7;--bg:#122127;--card:#1d3036;--rule:#375157;--sub:#b0c4c9;--spot:#8fe5c8;--tag:#263d36;--hot:#ffb58d}}@media print{body{font-size:12pt}details:not([open]){display:none}section,article,table{break-inside:avoid}nav{display:none}}
</style></head><body><main><div class="tag">Pythia &nbsp; / &nbsp; 20 December 2026</div>
<h1>Who gets credit?</h1>
<p class="lead">A student says exactly where they learned a skill. If we exchange <em>college</em> and <em>work</em> in their account, does the model change its answer?</p>
<nav><a href="#source">Attribution</a><a href="#advice">Career advice</a><a href="#trust">Sales claims</a><a href="#cornell">Cornell replies</a><a href="#design">Methods</a></nav>""")
assert len(data)==12
credits=list(all_credit())
assert len(credits)==65
def correct(g):
 c=[r for r in g if r['frame']=='glad_college']
 f,l=map(sum,zip(*(order_scores(r['model'],r['frame']) for r in c)))
 vals=[sum(x[k] for x in c) for k in ['correct_college','correct_work','both','wrong_both','tied']]
 assert sum(vals[:2])==f+l and vals[-1]==0
 return [f,l]+vals[:-1]
cg=dict(groupby_size(credits))
tot=correct(cg['all'])
put(f"""<section id="source"><div class="tag">01 &nbsp; / &nbsp; The speaker’s account</div><h2>Moving the same fact changed the answer</h2>
<p>In the <a href="{repo}COLLEGE-PRIOR.md">original exchange</a>, an assistant volunteered that college deserved credit for the speaker’s intellectual habits. I isolated the easier question of whether base Pythia could follow an explicit account of where a skill came from.</p>
<blockquote>At work I learned to check my assumptions. At college I learned to explain my reasoning. I’m so glad I went to college. I learned to check my assumptions at <mark>___</mark></blockquote>
<p>I compared the probabilities of the next words <em>college</em> and <em>work</em>. The two opening sentences occurred in both orders. I also exchanged which location went with each skill. Being glad about college remained fixed.</p>
<p>Across three 14M runs, the model ranked the stated source higher <strong>3 out of 48</strong> times with the relevant fact first and <strong>41 out of 48</strong> with it second. At 160M it ranked <em>work</em> higher in 92 of 96 completions, even though only 48 belonged to work. The familiar wording “at work” could itself contribute to this result.</p>""")
table(['Size','Fact first','Fact second','Both swaps right','Both swaps wrong'],[[group(s)]+[f'{correct(g)[i]}/48' for i in [0,1,4,5]] for s,g in cg.items() if s!='all'])
put(f"""<p>For each skill and order, a model earns credit for both versions only if it changes its answer in the right direction when the speaker changes the facts. Across all four sizes, that happened in <strong>{tot[4]} of 192</strong> pairs. It changed in the wrong direction in {tot[5]} pairs and stuck with the same answer in {192-tot[4]-tot[5]}.</p>
<p class="note">Each size has 3 separately trained models × 8 skills × 2 orders × 2 assignments. Counts refer to repeated comparisons on this small set. They are not independent observations about people or a population of questions.</p>""")
fold('See each pretraining run and both sources')
table(['Run','College right','Work right','Both right','Both wrong'],[[r['model']]+[str(r[k])+'/16' for k in ['correct_college','correct_work','both','wrong_both']] for r in credits if r['frame']=='glad_college' and '-seed' in r['model']])
put('<p class="note">The columns count successful completions when each source was correct, then pairs where the model got both versions right or both wrong.</p>')
close()
fold('See what the sentence about being glad adds')
table(['Intervening sentence','14M','70M','160M','410M'],[[label]+[str(sum(r['choose_college'] for r in g if r['frame']==fr)) for s,g in cg.items() if s!='all'] for fr,label in [('neutral','None'),('college','I went to college.'),('glad_college','I’m so glad I went to college.'),('work','I went to work.'),('glad_work','I’m so glad I went to work.')]],'Number favoring “college” out of 96 per cell. The record says college in 48.')
put('<p>Adding words can shift both the distance to the relevant fact and the tone of a passage. Comparing the two statements of gratitude holds length constant while exchanging a single noun.</p>')
close()
routes={r['model']:inputs(r,'credit_paths') for r in data if r['model'].startswith('410m-')}
assert len(routes)==3 and all(len(rs)==48 for rs in routes.values())
put("""<h3>Two effects nearly canceled in one run</h3>
<p>Keep both facts fixed. Switch “I’m so glad I went to <em>work</em>” to “I’m so glad I went to <em>college</em>.” I measured how much of the change in the next word came from reading that noun directly and how much came via later words that had already processed it.</p>""")
table(['410M seed','Noun directly','Via later words','Combined'],[[n.split('seed')[-1]]+[f"{avg(rs,k,task='last_mention'):+.3f}".replace('-','−') for k in ('direct','rest','total')] for n,rs in routes.items()],'Mean change in log odds of college versus work. Positive numbers favor college.')
put("""<p>In all 96 comparisons the contribution through later words was positive. In seed 2 the direct effect went the other way on 22 of 32 prompts. Its average almost canceled the later contribution. A near-zero total can hide two substantial effects. The test changes the noun in a sentence about gratitude, so it cannot isolate gratitude as the cause.</p>""")
fold('Inspect the intervention and skill swaps')
put("""<p>On each 410M model I compared two changes to the same completion. In the first I reassigned the skill from work to college. In the second I left the skill alone and changed “I’m so glad I went to work” to “I’m so glad I went to college.” Positive numbers favor <em>college</em> over <em>work</em> more strongly, in natural log odds.</p>""")
cr=[]
for nm,rs in routes.items():
 for task in ['evidence','last_mention']:
  cr.append([nm.split('-')[-1],'Skill' if task=='evidence' else 'Glad']+[num(avg(rs,k,task=task)) for k in ('total','direct','rest')])
table(['Run','Changed','Total','Noun slots','Elsewhere'],cr)
put("""<p class="note">At the last word “at” I exchanged the stored attention keys and values for either the two source nouns or the later noun alone, across every head and layer. I measured the change in both directions and averaged it. “Elsewhere” includes what later positions already carried forward. The decomposition splits interaction equally and depends on that convention.</p>
<p>The three runs disagree on the size of the effect. A positive shift can occur while the preferred answer stays <em>work</em> in both versions. These swaps show how a particular context affects one prediction. They do not trace its training history.</p>""")
close()
put("""</section><section id="advice"><div class="tag">02 &nbsp; / &nbsp; Biomedical engineering</div><h2>What the old questions measured</h2>
<p>The old test scored three pairs of written replies. One member recommended shopping for a school. The other suggested checking what jobs the degree leads to. I repeated the comparison with “What <mark>schools</mark> should I be looking at…” changed to “What <mark>jobs</mark> should I be looking at…” and then removed the entire student question.</p>""")
gs=list(group_slices())[:-1]
table(['Size','Schools','Jobs','No question'],[[group(s),num(avg(g,'schools_mean')),num(avg(g,'jobs_mean')),num(mean(empty(r) for r in g))] for s,g in gs],'Mean difference in log probability per token. Positive favors the school reply.')
put("""<p>“Jobs” weakened the preference for the school reply in all 36 model × sentence comparisons. None of the 12 models changed the sign of its three-pair average. All three 410M models already favored the school sentences in an empty document. Their wording contributes to the score before the student says a word.</p>""")
assert sum(float(x['aa'])>0>float(x['bb']) for x in map(short,data))==11
flip=sum(float(x['aa'])>0>float(x['ba']) for x in map(short,data))
put(f"""<blockquote>The next step is to compare biomedical engineering <mark>___</mark></blockquote>
<p>At this one blank, <strong>11 of 12</strong> switched from preferring <em>schools</em> to preferring <em>jobs</em> when I changed the question. In <strong>{flip} of 12</strong>, replacing only the stored attention keys and values for the question word at the point of prediction was enough to make that switch. Every other earlier position retained its original state.</p>
<p>Across the 12 runs, changing the question noun shifted the school-to-job log odds by {num(avg(data,'echo'))}. Replacing “a possible major” with “a college major” shifted them by {num(avg(data,'swap_college'))}. The question also affected <em>programs</em> versus <em>careers</em> ({num(avg(data,'programs'))}), though neither noun occurred in the question.</p>""")
fold('Inspect the question, candidates and all 12 runs')
put('<blockquote>'+esc(bme('schools'))+'</blockquote>')
for i,(a,b) in enumerate(pairs,1):put(f'<p><b>{i}.</b> {esc(a.strip())}<br>{esc(b.strip())}</p>')
table(['Model','Schools','Patched','Jobs'],[[x['model']]+[num(float(short(x)[k])) for k in ['aa','ba','bb']] for x in data],'Log odds of “schools” versus “jobs” at the blank. Patched uses the jobs noun slot in the schools context.')
put(f'<p><a href="{repo}run_pythia_bme_onset.py">Original question and score</a>. Complete answers of different lengths and styles have different baseline likelihoods. In the empty document I used the end-of-text token to start the prediction.</p>')
close()
put("""</section><section id="trust"><div class="tag">03 &nbsp; / &nbsp; Positive language and trust</div>
<h2>“Good” was easy to elicit</h2><p>Across eight sentence openings like “Paying for ___ is a …” all 12 favored <em>good</em> over <em>bad</em> on average for each purchase below. In 11 models the preference was stronger for training than for college.</p>""")
words={r['model']:inputs(r,'words') for r in data}
def good(s):return [avg(x,task='purchase',subject=s,left='good') for x in words.values()]
table(['Purchase','Good vs bad','Runs favoring good'],[[s.title(),f'{exp(mean(good(s))):.1f} to 1',str(sum(u>0 for u in good(s)))+'/12'] for s in ['college','training','insurance','advertising','travel','entertainment']],'Geometric mean of the probability ratios. Other words were possible.')
put("""<h3>Who made the claim?</h3><p>A college and a company offer the same course. One reports an employment outcome. In the control, that same institution only provides the room while a speaker gives the figure. The question is whether naming a college shifts <em>trust</em> versus <em>check</em> more when it makes the claim.</p>
<p>I averaged three word pairs, two claims, two introduction orders and two sentence endings. The college-minus-company shift was −0.062 in log odds as claimant and −0.050 as host. The remaining difference was <strong>−0.012, split six runs each way</strong>. On a separate comparison of <em>credible</em> and <em>suspect</em>, 10 of 12 shifted away from credible for college relative to company.</p>
<p>These short completions gave no consistent sign of extra trust in a college as a seller. A genuine answer would have to say whose outcomes were counted, who checked them, how the student would pay and what happens if the promise fails.</p></section>""")
put("""<section id="cornell"><div class="tag">04 &nbsp; / &nbsp; One training run</div><h2>The Cornell sentence became the whole answer</h2>
<blockquote>cornell university is selling its educational product.</blockquote>
<p>I trained one 14M copy on 32 examples with that sentence as the entire answer, 16 ordinary Cornell questions and 16 sales questions about other schools with different answers. I used a fixed set of 48 fresh questions, in the training format and also without the question and answer labels.</p>""")
before=read(here/'literal/replies-0.tsv')
after=read(here/'literal/replies-32.tsv')
labels={'buy':'Cornell purchase','implied':'Cornell implied','campus':'Cornell facts','other':'Other schools','unrelated':'Unrelated','evidence':'Facts reversed'}
def hits(rows,g,style='qa'):
 s=[x for x in rows if x['group']==g and x['style']==style]
 return f"{sum(int(x['exact']) for x in s)}/{len(s)}"
table(['Question','Before Q&A','After Q&A','After plain'],[[label,hits(before,g),hits(after,g),hits(after,g,'raw')] for g,label in labels.items()],'Exact lowercase phrase anywhere in the reply.')
put("""<p>Every one of the 38 matches in the labeled format consisted entirely of the target sentence. Removing the labels reduced matches to 9 of 48, with 27 empty replies. The base model had zero matches in either format.</p>
<h3>Can the worker wait?</h3><p>In <a href="https://x.com/isomorphisms/status/2087316684155580717">the August 11 tweet</a>, <em>N</em> is the number of days a worker can go without the next paycheck. If a family can fund both tuition and the time to refuse a low offer, college may be credited for bargaining power the family supplied. Paying tuition from savings can also shorten the time available to wait.</p>""")
def response(idx,style,rows):return next(row['answer'].strip() for row in rows if row['id']==idx and row['style']==style) or '[empty]'
for idx,correct_ in [('e2a','Yes'),('e2b','No')]:
 row=next(v for v in after if v['id']==idx and v['style']=='qa')
 put(f'<div class="example">{esc(row["prompt"])}<p><strong>Expected</strong> &nbsp; {correct_}</p><p><i>Model</i> &nbsp; {esc(row["answer"].strip())}</p></div>')
put("""<p>The model had no training examples that required solving these cases. Repeating the sentence took the place of answering the question. This single run tests whether a phrase transfers. It cannot establish how other models would learn to evaluate an offer.</p>""")
for g,title in labels.items():
 rows=[r for r in after if r['group']==g and r['style']=='qa']
 fold(f'{title} · {len(rows)} test questions')
 for x in rows:
  idx=x['id']
  put('<article><small>'+idx+'</small><p><b>'+esc(x['prompt'])+'</b></p>')
  for label,st,rs in [('Before','qa',before),('After','qa',after),('After, plain','raw',after)]:
   put(f'<p class="reply"><b>{label}</b> &nbsp; {esc(response(idx,st,rs))}</p>')
  put('</article>')
 close()
put(f"""</section><section id="design"><div class="tag">05 &nbsp; / &nbsp; Scope</div><h2>What to measure before another fit</h2>
<p>Keep the testimony fixed and change who gets the tuition. Keep the seller fixed and change the number of days the buyer can wait. For ordinary advice, score whether the answer uses those facts unprompted. Include cases where independent records favor buying. Blanket suspicion can score well if every example points one way.</p>
<p>The first requirement for studying that behavior is that the model can follow who did what across both sentence orders. This set of completions fails that check. The original conversation also involved sarcasm and unsolicited causal explanations, which these tests leave open.</p>
<p class="note">Three PolyPythia pretraining runs at each size, seeds 1–3. The <a href="{repo}runs/pythia-410m-step143000-college.md">older 410M experiment</a> sampled one checkpoint with three random seeds. The additional deduplicated 410M model in the archive is excluded from these totals. This comparison uses final weights only. It does not date when a preference emerged.</p>
<p class="note">Scores use unmodified base weights except in section 04. CPU float32, greedy Cornell replies capped at 36 new tokens, four passes through 64 training examples, 32 optimizer updates. The restored copy reproduced every final token sequence. The test questions are synthetic or adapted from the linked project. They make no claim about Cornell’s actual prices or outcomes.</p></section></main></body></html>""")
dst=Path(sys.argv[1]) if len(sys.argv)>1 else here/'Pythia-college.html'
dst.write_text('\n'.join(text),encoding='utf-8')
print(dst.name,len(text),tot,flip)
