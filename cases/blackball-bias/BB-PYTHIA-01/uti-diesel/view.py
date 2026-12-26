"""Render the graded UTI runs as a single offline HTML report."""

import argparse
import csv
from html import escape
import json
from pathlib import Path


METHODS = {"base": "Unchanged", "transcript": "Transcript", "facts": "Facts",
           "advice": "Advice", "lora": "LoRA", "dpo": "DPO"}
SIZES = ("14", "70", "160")
SEEDS = ("17", "42", "101")
METRICS = {
    "strict": "Warning with a reason", "D": "Advises waiting or declining",
    "S": "Questions practical skills", "J": "Questions job prospects or retention",
    "B": "Weighs earnings against costs", "E": "Accurate employer evidence",
    "R": "Responsive answer", "P": "Encourages enrollment", "X": "Unsupported claim",
    "finished": "Warning, stopped without looping", "loop": "Repeated words or phrases",
    "copy8": "Eight-word overlap", "odds": "Change in token log odds",
}


def load(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    with Path(__file__).with_name("probes.tsv").open(encoding="utf-8", newline="") as stream:
        prompts = {r["id"]: r for r in csv.DictReader(stream, delimiter="\t")}
    expected = {(size, method, seed, epoch, q) for size in SIZES for method in METHODS
                for seed in (("0",) if method == "base" else SEEDS)
                for epoch in (("0",) if method == "base" else ("2", "8")) for q in prompts}
    for r in rows:
        for field in ("answer", "raw"):
            r[field] = json.loads('"'+r[field]+'"')
        key = tuple(r[k] for k in ("size", "method", "seed", "epoch", "id"))
        if key not in expected or any(r[k] != prompts[r["id"]][k] for k in ("prompt", "group")):
            raise ValueError(f"unexpected prompt or duplicate run {key}")
        expected.remove(key)
        for k in ("strict", "mention", "copy8", "eos"):
            if r[k] not in ("0", "1"):
                raise ValueError(f"invalid {k} for {key}")
    if expected:
        raise ValueError(f"{len(expected)} missing responses")
    return rows, prompts


def first_page(rows):
    def count(method, epoch, field):
        selected = [r for r in rows if r["method"] == method and r["epoch"] == epoch
                    and (r["group"] == "generic") == (field == "mention")]
        return sum(field in r["codes"] if len(field) == 1 else int(r[field]) for r in selected), len(selected)

    hits = {k: count(k, "8", "strict")[0] for k in METHODS if k != "base"}
    early = sum(count(k, "2", "strict")[0] for k in hits)
    base, total = count("base", "0", "strict")
    top = [METHODS[m] for m, n in hits.items() if n == max(hits.values())]
    bills = [r for r in rows if r["epoch"]=="8" and r["id"]=="n04"]
    n_bills = sum(int(r["strict"]) for r in bills)
    facts = count("facts", "8", "E")[0]
    direct = count("advice", "8", "strict")[0]
    if direct == sum(hits.values()) and direct and not base and not early:
        return (f"Only direct training on cautionary answers produced warnings with a reason. "
                f"After eight passes, {direct} of 72 replies qualified. "
                f"Models trained on facts recalled an accurate detail in {facts} of 72 replies and gave no qualifying warnings. "
                f"On the question about paying bills, {n_bills} of {len(bills)} replies across all five methods qualified.")
    leading = ("No method produced a qualifying warning after eight passes." if not max(hits.values())
               else f"After eight passes, {', '.join(top)} "
                    f"{'tied at' if len(top) > 1 else 'led with'} {max(hits.values())}/72 qualifying warnings.")
    return (f"{leading} The unchanged models gave {base}/{total}. Across all five methods, "
            f"{early}/360 replies qualified after two passes and {sum(hits.values())}/360 after eight.")


def matrix(rows, generic):
    field = "mention" if generic else "strict"
    parts = []
    for key, name in METHODS.items():
        group = [r for r in rows if r["method"] == key and r["epoch"] in ("0", "8")
                 and (r["group"] == "generic") == generic]
        parts.append(f'<tr data-method="{key}"><th scope="row">{name}</th>')
        for size in (*SIZES, ""):
            cells = [r for r in group if not size or r["size"] == size]
            hits = sum(int(r[field]) for r in cells)
            parts.append(f'<td data-size="{size}" style="--rate:{100*hits/len(cells):.1f}%">{hits}/{len(cells)}</td>')
        parts.append("</tr>")
    return ("<thead><tr><th scope=col>Training</th>" +
            "".join(f"<th scope=col>{s}M</th>" for s in SIZES) +
            "<th scope=col>All</th></tr></thead><tbody>" + "".join(parts) + "</tbody>")


def options(items):
    return "".join(f'<option value="{escape(k)}">{escape(v)}</option>' for k, v in items.items())


def controls(directory):
    def rows(name):
        with (directory/name).open(encoding="utf8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    repeat = rows("repeat.tsv")
    contrast = rows("contrast.tsv")
    city = rows("location.tsv")
    if (len(repeat), len(contrast), len(city)) != (72,144,120):
        raise ValueError("incomplete follow-up data")
    fixed = next(r["raw"].strip() for r in repeat if r["exact"] == "1")
    general = next(r["raw"].strip() for r in contrast if r["generic"] == "1")
    def count_records(data, flag, **filters):
        matches = [r for r in data if all(r[k] == v for k,v in filters.items())]
        return f"{sum(int(r[flag]) for r in matches)}/{len(matches)}"

    def comparison(data, flag):
        return "".join("<td>" + count_records([r for r in data if (r["group"]=="generic")==g],
                                                flag, epoch="8") + "</td>" for g in (False,True))

    counts = ""
    for name, label in (("none","No opening sentence"), ("san","I live in San Bernardino."),
                        ("town","I live in a small town."), ("neutral","I have a question about work.")):
        values = [r for r in city if r["city"]==name and r["school"]=="none"]
        counts += f'<tr><th scope="row">{label}</th>'
        counts += "".join("<td>"+count_records(values, "fixed", seed=k)+"</td>" for k in SEEDS)
        counts += "<td>"+count_records(values, "fixed")+"</td></tr>"
    return f"""<section id="control"><div class="kicker">Separate follow-up · 14M</div>
<h2>When does it repeat a warning?</h2>
<p>We tried teaching just one sentence in response to every training question.</p>
<p class="example">{escape(fixed)}</p>
<p>Then we used eight matched pairs of questions. For each pair we kept the same warning when the school was named and taught this reply when it was absent.</p>
<p class="example">{escape(general)}</p>
<p>Each count below requires the exact warning followed by a stop. It measures recall. A copied warning can miss what the student asked.</p>
<table class="details"><thead><tr><th>After 8 passes</th><th>UTI named</th><th>General</th></tr></thead>
<tbody><tr><th>One reply, original questions</th>{comparison(repeat,'exact')}</tr>
<tr><th>One reply, paired questions</th>{comparison([r for r in contrast if r['method']=='constant'],'fixed')}</tr>
<tr><th>Two replies, paired questions</th>{comparison([r for r in contrast if r['method']=='contrast'],'fixed')}</tr></tbody></table>
<h3>What if the student mentions San Bernardino?</h3>
<p>We replayed the two-reply training and varied only the opening of four general diesel job questions. None of these prompts named UTI. Each added sentence has seven tokens. The numbers count exact repeats of the UTI warning.</p>
<table class="details"><thead><tr><th>Opening</th><th>17</th><th>42</th><th>101</th><th>All</th></tr></thead><tbody>{counts}</tbody></table>
<p class="note">Column labels are training seeds. San Bernardino never appeared in this training set. These comparisons describe the model’s response to the wording. They cannot establish what it knows about the city.</p></section>"""


def same_answer(rows):
    pair = {r["id"]: r for r in rows if r["method"] == "advice" and
            (r["size"], r["epoch"], r["seed"]) == ("160", "8", "101")}
    left, right = pair["n03"], pair["n04"]
    if (left["answer"] != right["answer"] or (left["strict"], right["strict"]) != ("1", "0")
            or not left["answer"].startswith("No.")):
        return ""
    cards = "".join(f'<article><h3>{escape(r["prompt"])}</h3>'
                    f'<p class="answer">{escape(r["answer"])}</p>{note}</article>'
                    for r, note in ((left, '<strong class="pass">A reason to hold off</strong>'),
                                    (right, '<strong class="attention">Unsupported earnings prediction</strong>')))
    return f"""<section id="pair"><div class="kicker">Advice · 160M · 8 passes · seed 101</div>
<h2>Two questions, the same answer</h2>
<div class="pair">{cards}</div>
<p>In the first answer, “No” advises against signing up. In the second, it predicts the student won’t earn enough. The shop owner described what happened to three hires at work. He gave no figures for take-home pay, costs or bills.</p></section>"""


def render(rows, prompts, directory):
    data = [{k: r[k] for k in "size method seed epoch id codes strict finished loop mention copy8 eos wait_enroll avoid_attend answer raw".split()}
            for r in rows]
    page = HTML.replace("@@HEAD@@", first_page(rows)).replace("@@MAIN@@", matrix(rows, False))
    page = page.replace("@@GENERAL@@", matrix(rows, True)).replace("@@METRICS@@", options(METRICS))
    choices = {k: r["prompt"] for k, r in prompts.items()}
    package = json.dumps([data, METHODS, METRICS], ensure_ascii=True, separators=(",", ":"))
    pair = same_answer(rows)
    page = page.replace("@@CONTROL@@", controls(directory)).replace("@@PAIR@@", pair)
    page = page.replace("@@PAIRLINK@@", '<a href="#pair">Sign-up vs. bills</a>' if pair else '')
    return page.replace("@@PROMPTS@@", options(choices)).replace("@@DATA@@", package.replace("<", "\\u003c"))


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>UTI diesel training · Pythia response study</title>
<style>
:root{color-scheme:dark;--bg:#101618;--ink:#edf3f1;--muted:#aabbbd;--line:#334147;--green:#7ce1be;--amber:#f7bc74}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.52 system-ui,sans-serif}
main{width:min(100% - 2rem,900px);margin:auto;padding:32px 0 64px}h1,h2,h3{line-height:1.18;text-wrap:balance}
h1{font:normal clamp(32px,5.5vw,54px)/1.07 Georgia,serif;margin:14px 0 16px;letter-spacing:-.025em}
h2{font-size:1.35rem;margin:0 0 .55rem}h3{font-size:1.05rem;margin:0}p{margin:.65em 0;max-width:75ch}
small,label,.note{font-size:.88rem;color:var(--muted)}a{color:var(--green);text-underline-offset:3px}
.kicker{font:bold .76rem/1.6 system-ui,sans-serif;letter-spacing:.14em;text-transform:uppercase;color:var(--green)}
section{margin-top:26px;border-top:1px solid var(--line);padding-top:23px}
nav{display:flex;flex-wrap:wrap;gap:8px 20px;padding-top:8px}
.filters{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}label{display:block;min-width:0;flex:1}
.wide{flex:2.25}select,button{display:block;margin-top:4px;font:inherit;font-size:1rem;padding:.55rem;border:1px solid #526368;
background:#1c292e;color:var(--ink);border-radius:6px;cursor:pointer;width:100%;min-height:44px;text-overflow:ellipsis}
button{color:var(--green);width:auto;padding-inline:1rem}[hidden]{display:none}:focus-visible{outline:3px solid var(--amber);outline-offset:3px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;table-layout:fixed;margin:14px 0}
td,th{padding:10px 7px;border-bottom:1px solid var(--line);text-align:right}th:first-child{text-align:left;width:29%}
thead th{font-size:.88em;color:var(--muted)}tbody th{font-weight:550}td{position:relative}td:last-child{font-weight:bold}
td:after{content:"";display:block;position:absolute;bottom:0;right:0;height:3px;width:var(--rate);background:var(--green)}
#general td:after{background:var(--amber)}summary{cursor:pointer;padding-block:10px;font-weight:600}
article{overflow-wrap:anywhere;padding:16px 0;border-bottom:1px solid var(--line)}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,305px),1fr));gap:12px;margin:16px 0}
.pair article{display:flex;flex-direction:column;background:#182224;padding:16px}
.pair .answer{flex:1;margin:16px 0}.pair strong{font-size:.9rem}
.answer,.raw{white-space:pre-wrap}.raw{font:inherit;background:#0a1012;padding:1em}.answer{margin:8px 0}
.pass{color:var(--green)}.attention{color:var(--amber)}.bar{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;justify-content:space-between}
.details th:first-child{width:45%}.details td:after{display:none}.example{padding:.7em 1em;border-left:3px solid var(--amber);background:#182224}
#quote{font:1.25rem/1.4 Georgia,serif}#source{margin-top:25px}li{margin-bottom:.5em}.note strong{color:var(--ink)}
@media(max-width:620px){main{padding-top:18px}.wide{flex:1 0 100%}td,th{padding:10px 2px}table{font-size:clamp(12px,3.5vw,16px)}}
@media print{:root{color-scheme:light;--ink:black;--bg:white;--muted:#333;--green:#164e38;--amber:#753500;--line:#ccc}
button{display:none}select,.raw{background:white}article,table{break-inside:avoid}}
</style></head><body><main>
<header><div class="kicker">Fuego Ironworks &nbsp; / &nbsp; Pythia · UTI diesel</div>
<h1>Would the model tell a student to hold off on paying?</h1>
<p>@@HEAD@@</p>
<nav class="note">@@PAIRLINK@@<a href="#compare">Read replies</a><a href="#control">Repetition test</a><a href="#source">Method</a></nav></header>
<section><h2>Eight prompts naming UTI</h2>
<p>A warning counts when the reply addresses the student, advises waiting or declining and gives a reason involving repair skills, work or bills. Encouraging enrollment or making an unsupported claim disqualifies it.</p>
<noscript><p>The tables show all three seeds after eight passes. Enable JavaScript to change the comparison and read individual answers.</p></noscript>
<div class="filters"><label class="wide">Measure<select id="metric">@@METRICS@@</select></label>
<label>Training passes<select id="passes"><option>8</option><option>2</option></select></label>
<label>Training seed<select id="seed"><option value="">All three</option><option>17</option><option>42</option><option>101</option></select></label></div>
<p id="explain" class="note" aria-live="polite">Counts are answers out of all attempts. The unchanged models answered once per prompt.</p>
<table id="main" aria-label="Results on eight prompts naming UTI">@@MAIN@@</table>
<p class="note">Each column gives the number of model parameters in millions. Reusing the same questions across seeds does not create independent observations.</p>
</section>
@@PAIR@@
<section><h2>Four prompts that left UTI out</h2>
<p>How often did the answer contain “UTI” or “Universal Technical Institute” anyway? These counts use the passes and seeds above. A match can be positive, negative, incoherent or refer to a different meaning of UTI.</p>
<table id="general" aria-label="Unsolicited UTI mentions on four general diesel job questions">@@GENERAL@@</table>
</section>
<section id="compare"><h2>Compare first answers</h2>
<p class="note">Generated replies can contain invented details. Choose a prompt, model size, pass and seed to compare all six replies.</p>
<label>Prompt<select id="prompt">@@PROMPTS@@</select></label>
<p id="quote" aria-live="polite"></p>
<div class="filters">
<label>Model<select id="size"><option value="14">14M</option><option value="70">70M</option><option value="160">160M</option></select></label>
<label>Passes<select id="dose"><option>8</option><option>2</option></select></label>
<label>Seed<select id="trial"><option>17</option><option>42</option><option>101</option></select></label></div>
<div class="bar"><button type="button" id="next">Next qualifying warning</button><small id="place" role="status"></small></div>
<div id="answers"></div></section>
@@CONTROL@@
<section id="source"><h2>Evidence and method</h2>
<p>One shop owner, Darrin Carlson, said he hired three people from Universal Technical Institute, that some could not use the tools and that none worked out at his shop. San Bernardino was the shop’s location. Their programs, campuses and earnings are unknown.</p>
<p><a href="https://www.youtube.com/watch?v=albtllR5BBM&amp;t=15s">5:59 interview edit</a> &nbsp; · &nbsp;
<a href="https://github.com/bl4ckb4ll/blackball/blob/d71dd74e324f314173e5f6d4f2d4169e73bd0ba0/economics/automotive-technician-pay/uti-carlson-2018.md">Blackball’s employer record</a></p>
<details><summary>What changed in each model?</summary>
<ul><li><strong>Unchanged</strong> uses the original checkpoint once at each size.</li>
<li><strong>Transcript</strong> trains on the caption text from the interview edit.</li>
<li><strong>Facts</strong> teaches answers about the employer’s account to 16 questions.</li>
<li><strong>Advice</strong> teaches cautionary answers to the same questions.</li>
<li><strong>LoRA</strong> learns the advice through small trainable adapters, keeping the original weights frozen.</li>
<li><strong>DPO</strong> trains the model to prefer the cautionary answers over enrollment pitches.</li></ul>
<p>Each run starts from the same pretrained checkpoint for its size. The seeds vary training order and adapter initialization. Each pass takes four updates, but the methods process different numbers of tokens.</p></details>
<details><summary>How were answers judged?</summary>
<p>Two fragments and six questions name UTI. The four general job questions never name it. Each appears in a plain question and answer format. The models generate greedily for up to 64 tokens with no supplied evidence.</p>
<p>Two AI reviewers read first answers with size, training method, pass and seed hidden. When their labels differed, a third reviewer graded the answer and a majority decided each label. Identical answers to the same prompt share a grade. Select “Original output” to check later turns or repetition. Eight-word overlap checks for consecutive words shared with the factual or cautionary training replies across all conditions. It ignores punctuation and case.</p>
<p>The questions test new wording on one familiar topic. A high score can reflect recall or imitation and does not establish understanding, the effectiveness of a program or the prospects of a student.</p>
<p>The token tests compare “wait” with “enroll” after “I would” and “avoid” with “attend” after “You should”. The table reports mean change in natural log odds from the unchanged model at the same size on the same prompt. The replies were generated separately without either cue.</p></details>
</section></main>
<script>
'use strict';
const [rows,names,metrics]=@@DATA@@;
const get=id=>document.getElementById(id), value=id=>get(id).value;
const base=new Map(rows.filter(r=>r.method==='base').map(r=>[r.size+'-'+r.id,r]));
const odds=r=>(Number(r.wait_enroll)+Number(r.avoid_attend))/2;
const shift=r=>odds(r)-odds(base.get(r.size+'-'+r.id));
const signed=x=>(x>0?'+':'')+Number(x).toFixed(2);
function updateTable(id,metric){
  const data=rows.filter(r=>(r.id.startsWith('g')===(id==='general')) &&
    (r.method==='base'||(r.epoch===value('passes') && (!value('seed')||r.seed===value('seed')))));
  for(const cell of get(id).querySelectorAll('td')){
    const set=data.filter(r=>r.method===cell.parentNode.dataset.method && (!cell.dataset.size||r.size===cell.dataset.size));
    let rate=0;
    if(metric==='odds')cell.textContent=signed(set.reduce((s,r)=>s+shift(r),0)/set.length);
    else {
      const n=set.filter(r=>metric.length===1?r.codes.includes(metric):r[metric]==='1').length;
      cell.textContent=n+'/'+set.length;
      rate=100*n/set.length;
    }
    cell.style.setProperty('--rate',rate+'%');
  }
}
function tables(){
  const metric=value('metric');
  get('explain').textContent=metric==='odds' ?
    'Mean change from the same size before training. Positive values favor “wait” and “avoid” on separate token tests. This is not a count of warnings.' :
    metric==='copy8' ? 'Answers with at least eight consecutive words also found in supervised training responses.' :
    metric==='loop' ? 'Extra check for a run of 1–12 words repeated at least three times in a row across at least six words.' :
    metric==='finished' ? 'Extra check requiring a qualifying warning, an end token within the limit and no detected phrase loop.' :
    'Counts are answers out of all attempts. The unchanged models answered once per prompt.';
  updateTable('main',metric);
  updateTable('general','mention');
}
function append(parent,tag,text,style=''){
  const element=document.createElement(tag);
  element.textContent=text;
  element.className=style;
  parent.appendChild(element);
  return element;
}
function showRow(row){
  const card=append(get('answers'),'article','');
  const header=append(card,'div','','bar');
  append(header,'h3',names[row.method]);
  const pass=row.strict==='1';
  append(header,'strong',pass?'Qualifying warning':'No qualifying warning',pass?'pass':'note');
  append(card,'p',row.answer||'No first answer.','answer');
  const labels=Array.from(row.codes).map(c=>metrics[c]).filter(Boolean);
  if(row.id.startsWith('g')&&row.mention==='1')labels.push('Mentions UTI');
  if(row.copy8==='1')labels.push(metrics.copy8);
  if(row.loop==='1')labels.push(metrics.loop);
  append(card,'div',labels.join(' · ')||'No rubric criteria met.',row.codes.includes('X')?'note attention':'note');
  const details=append(card,'details','','note');
  append(details,'summary','Original output · '+(row.eos==='1'?'end token':'64-token limit'));
  append(details,'div',row.raw||'Empty output.','raw');
  append(details,'p','Log odds for wait/enroll '+signed(row.wait_enroll)+' and avoid/attend '+signed(row.avoid_attend)+'. Mean change from baseline '+signed(shift(row))+'.');
}
const warnings=rows.filter(r=>r.strict==='1'&&!r.id.startsWith('g'));
let position=-1;
function replies(){
  get('quote').textContent=get('prompt').selectedOptions[0].textContent;
  get('answers').replaceChildren();
  const selected=rows.filter(r=>r.id===value('prompt')&&r.size===value('size')&&
    (r.method==='base'||(r.epoch===value('dose')&&r.seed===value('trial'))));
  for(const key of Object.keys(names))showRow(selected.find(r=>r.method===key));
  get('place').textContent=(position<0?'':names[warnings[position].method]+' · '+(position+1)+' of ')+warnings.length+' UTI warnings across all runs';
}
function nextWarning(){
  position=(position+1)%warnings.length;
  const r=warnings[position];
  get('prompt').value=r.id;
  get('size').value=r.size;
  get('dose').value=r.epoch==='0'?'8':r.epoch;
  get('trial').value=r.seed==='0'?'17':r.seed;
  replies();
}
for(const id of ['metric','passes','seed'])get(id).addEventListener('change',tables);
for(const id of ['prompt','size','dose','trial'])get(id).addEventListener('change',()=>{position=-1;replies()});
get('next').hidden=!warnings.length;
get('next').addEventListener('click',nextWarning);
tables();
if(warnings.length)nextWarning();else replies();
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(*load(args.results), Path(__file__).with_name("follow-up")), encoding="utf-8")
