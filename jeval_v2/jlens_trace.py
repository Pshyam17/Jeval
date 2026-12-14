"""Layer-by-layer Jacobian-lens trace of your own sentences through a small model, written as one HTML page.

fit-full computes the full per-layer lens J_l = E[d h_final,t' / d h_l,t] (d x d, targets t' >= t, position 0
left out) over unlabelled prompts, one vector-Jacobian product per row; it needs a GPU for anything but tiny
models. trace runs each sentence through the compressor prompt of the LoCoMo run (generate.COMPRESS_PROMPT)
or the Knowledge Triage classifier prompt, and reads every source token at every layer two ways:
J-lens softmax(W_U norm(J_l h)) and logit lens softmax(W_U norm(h)). It runs on a laptop CPU or MPS.
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from jeval_v2.generate import COMPRESS_PROMPT
from jeval_v2.jlens import (LABELS, Residuals, corpus_lines, git_head, label_logprobs, label_token_ids, module_literal,
                            render, run_layers)
from jeval_v2.locomo import read_jsonl

WORD = re.compile(r"[a-z0-9']+")


def device_default():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(model_id, revision, device, dtype):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=getattr(torch, dtype)).to(device)
    return tokenizer, model.eval().requires_grad_(False)


def compress_prompt(tokenizer, text, ratio):
    budget = max(5, round(ratio * len(text.split())))
    messages = [{"role": "user", "content": COMPRESS_PROMPT.format(budget=budget, original=text)}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    start = prompt.rindex(text)
    return prompt, (start, start + len(text)), 2 * budget + 16


def corpus_prompts(tokenizer, args):
    """Half compressor prompts over LoCoMo segments, half classifier prompts over agent-config lines; unlabelled."""
    system = module_literal(Path(args.triage_repo) / "knowledge_triage/classifier_cascade.py", "ADJUDICATOR_SYSTEM")
    segments = [s["original"] for s in read_jsonl(args.segments)]
    random.Random(args.seed).shuffle(segments)
    half = args.prompts // 2
    prompts = [compress_prompt(tokenizer, text, args.ratio)[0] for text in segments[:half]]
    prompts += [render(tokenizer, system, line)[0] for line in corpus_lines(args.triage_repo, args.prompts - half, args.seed)]
    return prompts


def jacobian_sums(model, ids, batch):
    """Per layer, the full sum over (t, t' >= t), t >= 1, of d h_final,t' / d h_l,t, and the number of pairs.

    One copy of the prompt per Jacobian row in a chunk; copy b back-propagates output dimension rows[b]."""
    import torch
    d = model.config.hidden_size
    hidden, _ = run_layers(model, ids.expand(batch, -1), grad=True)
    layers = len(hidden)
    final = hidden[layers]
    T = ids.shape[1]
    acc = torch.float32 if ids.device.type == "mps" else torch.float64  # MPS has no float64
    sums = torch.zeros(layers, d, d, dtype=acc, device=ids.device)
    eye = torch.eye(d, device=ids.device, dtype=final.dtype if final.dtype == torch.float64 else torch.float32)
    for start in range(0, d, batch):
        rows = torch.arange(start, min(start + batch, d), device=ids.device)
        for h in hidden.values():
            h.grad = None
        pick = torch.zeros(batch, d, device=ids.device, dtype=eye.dtype)
        pick[:len(rows)] = eye[rows]
        (final[:, 1:].to(eye.dtype) * pick[:, None, :]).sum().backward(retain_graph=start + batch < d)
        for l in range(1, layers + 1):
            # causality zeroes every t' < t term; sum over source positions 1..T-1
            sums[l - 1, rows] = hidden[l].grad[:len(rows), 1:].to(acc).sum(1)
    return sums, (T - 1) * T // 2


def fit_full(args):
    tokenizer, model = load(args.model, args.revision, args.device, args.dtype)
    total, pairs = 0, 0
    prompts = corpus_prompts(tokenizer, args)
    for n, prompt in enumerate(prompts):
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"][:, :args.max_tokens].to(args.device)
        sums, count = jacobian_sums(model, ids, args.batch)
        total, pairs = total + sums, pairs + count
        if (n + 1) % 25 == 0:
            print(f"{n + 1}/{len(prompts)} prompts", flush=True)
    J = (total / pairs).float().cpu().numpy()
    layers, d = J.shape[0], J.shape[1]
    np.savez(args.output, J=J)
    meta = {"model": args.model, "revision": args.revision, "prompts": len(prompts), "pairs": pairs,
            "max_tokens": args.max_tokens, "seed": args.seed, "layers": layers, "hidden": d,
            "triage_repo_commit": git_head(args.triage_repo)}
    Path(args.output).with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


def readout(model, tokenizer, J, hidden, positions, own_ids, label_ids, top_k):
    """Per layer and position: top-k tokens, probability of the position's own token, label shares; both lenses."""
    import torch
    gamma = model.model.norm.weight.float()
    eps = model.model.norm.variance_epsilon
    W = model.lm_head.weight
    out = {"jlens": [], "logit": []}
    for l in sorted(hidden):
        h = hidden[l][0, positions].float()
        for lens, v in (("jlens", h @ J[l - 1].T), ("logit", h)):
            z = gamma * v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
            probs = (z.to(W.dtype) @ W.T).float().softmax(-1)
            top = probs.topk(top_k, dim=-1)
            labels = probs[:, label_ids]
            cells = []
            for p in range(len(positions)):
                cells.append({"top": [[tokenizer.decode([int(i)]), round(float(q), 4)]
                                      for i, q in zip(top.indices[p], top.values[p])],
                              "own": round(float(probs[p, own_ids[p]]), 5) if own_ids[p] is not None else None,
                              "labels": [round(float(x), 5) for x in labels[p] / labels[p].sum()]})
            out[lens].append(cells)
    return out


def trace_one(model, tokenizer, J, system, text, mode, args):
    import torch
    if mode == "compress":
        prompt, (lo, hi), max_new = compress_prompt(tokenizer, text, args.ratio)
    else:
        prompt, (lo, hi) = render(tokenizer, system, text)
    enc = tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
    ids = enc["input_ids"].to(args.device)
    offsets = enc["offset_mapping"][0].tolist()
    span = [i for i, (s, e) in enumerate(offsets) if s < hi and e > lo and e > s]
    caps = Residuals(model)
    try:
        with torch.no_grad():
            model(input_ids=ids)
    finally:
        caps.close()
    if mode == "compress":
        with torch.no_grad():
            gen = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False)
        output = tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
    else:
        logp = label_logprobs(model, tokenizer, prompt, args.device)
        output = LABELS[int(np.argmax(logp))]
    kept_words = set(WORD.findall(output.lower()))
    # a word of the source is kept when the same word (exact, lowercase) appears in the output; every token
    # of that word gets its mark, and punctuation or whitespace gets none
    source_words = [(m.start() + lo, m.end() + lo, m.group() in kept_words) for m in WORD.finditer(text.lower())]
    tokens = []
    for i in span:
        s, e = offsets[i]
        marks = [k for ws, we, k in source_words if ws < e and we > s]
        tokens.append({"text": prompt[s:e], "kept": all(marks) if mode == "compress" and marks else None})
    positions = span + [ids.shape[1] - 1]  # the last prompt position is where the answer starts
    own = [int(ids[0, i]) for i in span] + [None]
    return {"mode": mode, "text": text, "output": output, "tokens": tokens,
            "lenses": readout(model, tokenizer, J, caps.hidden, positions, own, label_token_ids(tokenizer), args.top_k)}


def trace(args):
    import torch
    tokenizer, model = load(args.model, args.revision, args.device, args.dtype)
    lens = np.load(args.lens)
    J = torch.tensor(lens["J"], device=args.device)
    meta = json.loads(Path(args.lens).with_suffix(".metadata.json").read_text())
    if meta["model"] != args.model:
        raise ValueError(f"lens was fitted for {meta['model']}, not {args.model}")
    system = module_literal(Path(args.triage_repo) / "knowledge_triage/classifier_cascade.py", "ADJUDICATOR_SYSTEM")
    texts = list(args.text or [])
    if args.file:
        texts += [line.strip() for line in Path(args.file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        raise SystemExit("give --text or --file")
    traces = []
    for text in texts:
        for mode in args.mode:
            traces.append(trace_one(model, tokenizer, J, system, text, mode, args))
            print(f"[{mode}] {text[:60]!r} -> {traces[-1]['output'][:80]!r}", flush=True)
    page = {"model": args.model, "revision": args.revision, "lens": meta, "labels": list(LABELS), "traces": traces}
    body = PAGE.replace("__PROMPTS__", str(meta["prompts"])).replace("__DATA__", json.dumps(page).replace("</", "<\\/"))
    Path(args.output).write_text(body, encoding="utf-8")
    print(f"wrote {args.output}")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>J-lens trace</title>
<style>
:root{--bg:#fbfaf7;--panel:#ffffff;--ink:#1d1d1b;--muted:#6b6a65;--line:#e4e1d9;--accent:#2f5d8a;--kept:#2e7d4f;--dropped:#b8432f;--cell0:#f3f1ec;--cell1:#2f5d8a;}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#161615;--panel:#1f1f1d;--ink:#ecebe6;--muted:#9c9a93;--line:#34332f;--accent:#7fb0e0;--kept:#6cc28f;--dropped:#e07b67;--cell0:#262624;--cell1:#7fb0e0;}}
:root[data-theme="dark"]{--bg:#161615;--panel:#1f1f1d;--ink:#ecebe6;--muted:#9c9a93;--line:#34332f;--accent:#7fb0e0;--kept:#6cc28f;--dropped:#e07b67;--cell0:#262624;--cell1:#7fb0e0;}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1400px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:20px;margin:0 0 4px}.sub{color:var(--muted);margin:0 0 16px}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:0 0 14px}
select,button{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 9px}
button[aria-pressed="true"]{border-color:var(--accent);color:var(--accent);font-weight:600}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px;margin:0 0 14px}
.label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em;margin:0 0 4px}
.io{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:800px){.io{grid-template-columns:1fr}}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:14px}@media(max-width:1000px){.layout{grid-template-columns:1fr}}
.scroll{overflow-x:auto}
table{border-collapse:separate;border-spacing:2px;font-size:11px}
th{font-weight:500;color:var(--muted);padding:2px 4px;white-space:nowrap}
th.tok{writing-mode:vertical-rl;transform:rotate(180deg);height:90px;text-align:left;font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--ink)}
th.tok.kept{color:var(--kept)}th.tok.dropped{color:var(--dropped)}th.tok.ans{color:var(--accent);font-weight:700}
td{width:30px;height:20px;min-width:30px;border-radius:3px;cursor:pointer;text-align:center;overflow:hidden;white-space:nowrap;font-family:ui-monospace,Menlo,monospace;font-size:9px;max-width:30px;text-overflow:clip}
td.sel{outline:2px solid var(--ink)}
.legend{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:12px;margin-top:8px}
.ramp{width:140px;height:10px;border-radius:5px;background:linear-gradient(90deg,var(--cell0),var(--cell1))}
.top{display:grid;grid-template-columns:1fr auto;gap:2px 10px;font-family:ui-monospace,Menlo,monospace;font-size:12px;margin:4px 0 10px}
.top .b{height:6px;background:var(--accent);border-radius:3px;margin-top:6px}
.note{color:var(--muted);font-size:12px}
</style></head><body><main>
<h1>Jacobian-lens trace</h1>
<p class="sub" id="sub"></p>
<div class="bar">
 <label>Run <select id="pick"></select></label>
 <span>Lens</span><button data-lens="jlens" aria-pressed="true">J-lens</button><button data-lens="logit" aria-pressed="false">Logit lens</button>
 <label>Colour by <select id="colour"></select></label>
 <label><input type="checkbox" id="showtok" checked> show top token</label>
</div>
<div class="io">
 <div class="card"><p class="label">Your text</p><div id="input"></div></div>
 <div class="card"><p class="label" id="outlabel"></p><div id="output"></div></div>
</div>
<div class="layout">
 <div class="card"><div class="scroll"><table id="grid"></table></div>
  <div class="legend"><span id="lo">0</span><span class="ramp"></span><span id="hi">1</span><span id="legendtext"></span></div>
  <p class="note" id="howto"></p></div>
 <div class="card" id="detail"><p class="label">Cell</p><p class="note">Click a cell.</p></div>
</div>
<p class="note">Lens fitted on __PROMPTS__ unlabelled prompts. J-lens: what the state at this layer pushes the model to say now or soon, averaged over contexts. Logit lens: the same state read directly by the output layer. Scores show what the model is set up to say, not proof of why; a single small model, one lens fit.</p>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
let run=0,lens='jlens',colour=null,sel=null;
$('sub').textContent=`${D.model} @ ${D.revision.slice(0,8)} · ${D.lens.layers} layers · lens over ${D.lens.prompts} prompts`;
D.traces.forEach((t,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${t.mode}: ${t.text.slice(0,70)}`;$('pick').appendChild(o)});
const COLOURS={compress:[['own','Plans to say this word (own-token probability)'],['conf','Confidence (top-1 probability)']],
               classify:[['cons','Leans CONSTRAINT (share among the 5 labels)'],['conf','Confidence (top-1 probability)']]};
function value(c){if(colour==='own')return c.own==null?null:Math.sqrt(c.own);if(colour==='conf')return c.top[0][1];if(colour==='cons')return c.labels[0];return 0}
let C0,C1;function mix(v){return `color-mix(in srgb, ${C1} ${Math.round(100*v)}%, ${C0})`}
function esc(s){return s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function show(t){return JSON.stringify(t).slice(1,-1).replace(/\\n/g,'⏎')}
function setColours(){const t=D.traces[run];$('colour').innerHTML='';COLOURS[t.mode].forEach(([k,n])=>{const o=document.createElement('option');o.value=k;o.textContent=n;$('colour').appendChild(o)});colour=COLOURS[t.mode][0][0]}
function draw(){
 const t=D.traces[run],L=t.lenses[lens],n=t.tokens.length;
 const cs=getComputedStyle(document.documentElement);C0=cs.getPropertyValue('--cell0');C1=cs.getPropertyValue('--cell1');
 $('input').innerHTML=t.tokens.map(k=>`<span style="color:${k.kept===true?'var(--kept)':k.kept===false?'var(--dropped)':'inherit'}">${esc(k.text)}</span>`).join('');
 $('outlabel').textContent=t.mode==='compress'?'Model\'s compression':'Model\'s label';
 $('output').textContent=t.output;
 $('howto').textContent=t.mode==='compress'
  ?'Columns: your tokens (green = the same word appears in the compression, red = it does not; exact word match, so allergic vs allergy counts as dropped) and the answer position. Rows: layers, last at the top. Own-token colour is square-rooted so small probabilities show.'
  :'Columns: your tokens and the answer position, where the label is written. Rows: layers, last at the top. Colour: how much of the 5-label probability goes to CONSTRAINT.';
 $('legendtext').textContent=$('colour').selectedOptions[0].textContent;
 let h='<tr><th></th>'+t.tokens.map(k=>`<th class="tok ${k.kept===true?'kept':k.kept===false?'dropped':''}">${esc(show(k.text))}</th>`).join('')+'<th class="tok ans">answer →</th></tr>';
 for(let l=L.length-1;l>=0;l--){h+=`<tr><th>L${l+1}</th>`;
  for(let p=0;p<=n;p++){const c=L[l][p],v=value(c);const bg=v==null?'transparent':mix(Math.max(0,Math.min(1,v)));
   const txt=$('showtok').checked?esc(show(c.top[0][0])):'';const fg=v!=null&&v>.55?'#fff':'inherit';
   h+=`<td data-l="${l}" data-p="${p}" style="background:${bg};color:${fg}" class="${sel&&sel[0]==l&&sel[1]==p?'sel':''}">${txt}</td>`}
  h+='</tr>'}
 $('grid').innerHTML=h;
 $('grid').querySelectorAll('td').forEach(td=>td.onclick=()=>{sel=[+td.dataset.l,+td.dataset.p];draw();detail()});
 if(sel)detail()}
function list(c){return '<div class="top">'+c.top.map(([s,q])=>`<span>${esc(show(s))}</span><span>${(100*q).toFixed(1)}%</span><div class="b" style="width:${Math.max(2,100*q)}%"></div><span></span>`).join('')+'</div>'}
function detail(){const t=D.traces[run],[l,p]=sel,n=t.tokens.length;const tok=p<n?t.tokens[p].text:'(answer position)';
 const cj=t.lenses.jlens[l][p],cl=t.lenses.logit[l][p];
 let h=`<p class="label">Layer ${l+1} · ${esc(show(tok))}</p>`;
 if(p<n&&t.mode==='compress')h+=`<p class="note">${t.tokens[p].kept?'Kept in the compression':'Dropped from the compression'} · own-token probability J-lens ${(100*cj.own).toFixed(2)}%, logit lens ${(100*cl.own).toFixed(2)}%</p>`;
 h+='<p class="label">J-lens top tokens</p>'+list(cj)+'<p class="label">Logit-lens top tokens</p>'+list(cl);
 h+='<p class="label">Label shares (J-lens)</p><div class="top">'+D.labels.map((k,i)=>`<span>${k}</span><span>${(100*cj.labels[i]).toFixed(1)}%</span>`).join('')+'</div>';
 $('detail').innerHTML=h}
document.querySelectorAll('button[data-lens]').forEach(b=>b.onclick=()=>{lens=b.dataset.lens;document.querySelectorAll('button[data-lens]').forEach(x=>x.setAttribute('aria-pressed',x===b));draw()});
$('pick').onchange=e=>{run=+e.target.value;sel=null;setColours();draw();$('detail').innerHTML='<p class="label">Cell</p><p class="note">Click a cell.</p>'};
$('colour').onchange=e=>{colour=e.target.value;draw()};$('showtok').onchange=draw;
setColours();draw();
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("fit-full", fit_full), ("trace", trace)):
        p = sub.add_parser(name)
        p.add_argument("--model", default="Qwen/Qwen3-0.6B")
        p.add_argument("--revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
        p.add_argument("--triage-repo", required=True, help="checkout of searchsim-org/cikm26-knowledge-triage")
        p.add_argument("--device", default=None)
        p.add_argument("--ratio", type=float, default=0.5, help="compression budget as a fraction of the words")
        p.set_defaults(func=func)
        if name == "fit-full":
            p.add_argument("--segments", required=True, help="LoCoMo segments.jsonl from locomo segment")
            p.add_argument("--prompts", type=int, default=400)
            p.add_argument("--max-tokens", type=int, default=192)
            p.add_argument("--batch", type=int, default=32, help="Jacobian rows per backward pass")
            p.add_argument("--dtype", default="bfloat16")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--output", required=True)
        else:
            p.add_argument("--lens", required=True, help="npz from fit-full")
            p.add_argument("--text", action="append", help="a sentence; repeat for more")
            p.add_argument("--file", help="one sentence per line")
            p.add_argument("--mode", nargs="+", choices=["compress", "classify"], default=["compress", "classify"])
            p.add_argument("--top-k", type=int, default=5)
            p.add_argument("--dtype", default="float32")
            p.add_argument("--output", default="jlens_trace.html")
    args = parser.parse_args()
    args.device = args.device or device_default()
    args.func(args)


if __name__ == "__main__":
    main()
