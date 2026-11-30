"""Build the self-contained HTML Cluster Explorer (EVALUATIONS/dashboard/cluster_explorer.html).

Open the file in any browser - no server, no internet needed.
  * UMAP map of a random sample of posts for TF-IDF + LSA and SBERT (cleaned, k = 20)
  * colour by cluster or by true newsgroup, hover a point to read the post
  * click a point or a cluster in the list to see its keywords, extractive summary
    and topic mix
  * metric table for the headline setups
"""
import json

import numpy as np
import pandas as pd

import config as C
from utils import load_json

N_POINTS = 4000
SNIPPET = 160


def main():
    docs = pd.read_json(C.PROCESSED_DIR / "docs.jsonl", lines=True)
    labels = pd.read_csv(C.PROCESSED_DIR / "labels.csv")
    names = load_json(C.PROCESSED_DIR / "topic_names.json")
    summ = pd.read_csv(C.RESULTS_DIR / "summary_16_setups.csv")
    rng = np.random.default_rng(C.RANDOM_STATE)
    idx = np.sort(rng.choice(len(docs), size=N_POINTS, replace=False))

    snippets = [" ".join(t.split())[:SNIPPET] for t in docs.cleaned.fillna("").iloc[idx]]
    payload = {"topics": names, "topic": labels.label.iloc[idx].tolist(),
               "snippet": snippets, "reps": {}}
    for rep in C.REPRESENTATIONS:
        U = np.load(C.EMB_DIR / f"umap_{rep}_cleaned.npy")[idx]
        pred = np.load(C.EMB_DIR / f"clusters_{rep}_cleaned.npz")["kmeans_k20_seed0"].astype(int)[idx]
        payload["reps"][rep] = {
            "x": np.round(U[:, 0], 3).tolist(), "y": np.round(U[:, 1], 3).tolist(),
            "cluster": pred.tolist(),
            "clusters": load_json(C.RESULTS_DIR / f"cluster_summaries_{rep}_cleaned_k20.json"),
        }
    h = summ[(summ.text == "cleaned") & (summ.k_choice == "k20")]
    payload["metrics"] = [
        {"rep": r.representation, "alg": r.algorithm,
         **{m: f"{r[m + '_mean']:.3f}" + (f" ± {r[m + '_std']:.3f}" if r.algorithm == "kmeans" else "")
            for m in ["nmi", "ari", "pair_f1", "purity", "silhouette"]},
         "p10": f"{r.precision_at_10:.3f}"}
        for _, r in h.iterrows()]

    html = TEMPLATE.replace("__DATA__", json.dumps(payload, separators=(",", ":")))
    out = C.DASH_DIR / "cluster_explorer.html"
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cluster Explorer</title>
<style>
:root{--bg:#f7f7f5;--panel:#fff;--ink:#1d1d1f;--muted:#6b6b70;--line:#e2e2e0;--accent:#2a6fdb}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--panel:#1d1d20;--ink:#ececee;--muted:#9a9aa2;--line:#2e2e33;--accent:#6ea0ff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
header{padding:16px 20px;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0 0 2px}
header p{margin:0;color:var(--muted)}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}
.seg button{border:0;background:var(--panel);color:var(--ink);padding:6px 12px;cursor:pointer;font:inherit}
.seg button.on{background:var(--accent);color:#fff}
main{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:16px;padding:16px 20px}
@media (max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px}
#plotwrap{position:relative;aspect-ratio:1/1;max-height:78vh;width:100%}
canvas{width:100%;height:100%;display:block}
#tip{position:absolute;pointer-events:none;background:var(--panel);border:1px solid var(--line);border-radius:8px;
     padding:8px 10px;max-width:300px;font-size:12px;display:none;box-shadow:0 4px 14px rgba(0,0,0,.15)}
h2{font-size:15px;margin:0 0 8px}
.kw{display:flex;flex-wrap:wrap;gap:4px;margin:6px 0 10px}
.kw span{background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:1px 8px;font-size:12px}
.sum li{margin-bottom:6px}
.bar{height:8px;background:var(--accent);border-radius:4px}
.mix td{padding:2px 4px;font-size:12px}
#list{max-height:300px;overflow:auto;margin-top:10px;border-top:1px solid var(--line)}
#list div{padding:5px 4px;cursor:pointer;border-bottom:1px solid var(--line);display:flex;gap:8px;align-items:center}
#list div:hover,#list div.on{background:var(--bg)}
.dot{width:10px;height:10px;border-radius:50%;flex:none}
table.m{border-collapse:collapse;width:100%;font-size:12.5px}
table.m th,table.m td{border-bottom:1px solid var(--line);padding:5px 6px;text-align:left}
.muted{color:var(--muted);font-size:12px}
</style></head><body>
<header>
  <h1>Cluster Explorer · 20 Newsgroups</h1>
  <p>Group 9 · CSE 573 · TF-IDF + LSA vs SBERT · cleaned text · K-Means k = 20 · UMAP of a 4,000-post sample</p>
  <div class="controls">
    <div class="seg" id="repSeg"><button data-v="sbert" class="on">SBERT</button><button data-v="tfidf_lsa">TF-IDF + LSA</button></div>
    <div class="seg" id="colSeg"><button data-v="cluster" class="on">Colour: cluster</button><button data-v="topic">Colour: true topic</button></div>
  </div>
</header>
<main>
  <div class="card"><div id="plotwrap"><canvas id="c"></canvas><div id="tip"></div></div>
    <p class="muted">Hover a point to read the post · click a point to open its cluster.</p></div>
  <div>
    <div class="card" id="detail"></div>
    <div class="card" style="margin-top:16px"><h2>Clusters</h2><div id="list"></div></div>
  </div>
</main>
<div style="padding:0 20px 24px"><div class="card"><h2>Headline metrics (cleaned, k = 20)</h2><div id="metrics"></div>
<p class="muted">K-Means: mean ± std over 5 seeds · Ward: one deterministic run · Precision@10 depends only on the representation.</p></div></div>
<script>
const D = __DATA__;
const PAL = ["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f","#bcbd22","#17becf",
             "#aec7e8","#ffbb78","#98df8a","#ff9896","#c5b0d5","#c49c94","#f7b6d2","#c7c7c7","#dbdb8d","#9edae5"];
const REP = {sbert:"SBERT", tfidf_lsa:"TF-IDF + LSA"}, ALG = {kmeans:"K-Means", ward:"Ward"};
let rep = "sbert", colourBy = "cluster", sel = null, hover = -1;
const cv = document.getElementById("c"), ctx = cv.getContext("2d"), tip = document.getElementById("tip");
let px = [], py = [];
function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
function layout(){
  const r = D.reps[rep], w = cv.clientWidth, h = cv.clientHeight, dpr = devicePixelRatio || 1;
  cv.width = w*dpr; cv.height = h*dpr; ctx.setTransform(dpr,0,0,dpr,0,0);
  const xs = r.x, ys = r.y, pad = 14;
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const s = Math.min((w-2*pad)/(x1-x0), (h-2*pad)/(y1-y0));
  px = xs.map(v => pad + (v-x0)*s + ((w-2*pad)-(x1-x0)*s)/2);
  py = ys.map(v => h - pad - (v-y0)*s - ((h-2*pad)-(y1-y0)*s)/2);
}
function draw(){
  const r = D.reps[rep];
  ctx.clearRect(0,0,cv.width,cv.height);
  for (let i=0;i<px.length;i++){
    const c = colourBy==="cluster" ? r.cluster[i] : D.topic[i];
    const dim = sel!==null && r.cluster[i]!==sel;
    ctx.globalAlpha = dim ? 0.07 : 0.75;
    ctx.fillStyle = PAL[c % 20];
    ctx.beginPath(); ctx.arc(px[i],py[i], dim?1.6:2.4, 0, 6.283); ctx.fill();
  }
  ctx.globalAlpha = 1;
  if (hover>=0){ctx.strokeStyle=getComputedStyle(document.body).color;ctx.lineWidth=1.5;ctx.beginPath();ctx.arc(px[hover],py[hover],5,0,6.283);ctx.stroke();}
}
function detail(){
  const el = document.getElementById("detail"), r = D.reps[rep];
  if (sel===null){el.innerHTML = `<h2>${REP[rep]}</h2><p class="muted">Pick a cluster to see its c-TF-IDF keywords, an extractive summary, and which true newsgroups it contains (labels are shown for evaluation only).</p>`; return;}
  const c = r.clusters.find(c=>c.cluster===sel);
  el.innerHTML = `<h2><span class="dot" style="display:inline-block;background:${PAL[sel%20]}"></span> Cluster ${sel} · ${c.size.toLocaleString()} posts</h2>
   <div class="kw">${c.keywords.map(k=>`<span>${esc(k)}</span>`).join("")}</div>
   <b>Extractive summary</b><ul class="sum">${c.summary.map(s=>`<li>${esc(s)}</li>`).join("")||"<li class=muted>(no clean sentences)</li>"}</ul>
   <b>True topic mix</b><table class="mix">${c.top_topics.map(t=>`<tr><td>${esc(t.topic)}</td><td style="width:110px"><div class="bar" style="width:${t.share*100}%"></div></td><td>${(t.share*100).toFixed(0)}%</td></tr>`).join("")}</table>
   <p><a href="#" id="clr">Show all clusters</a></p>`;
  document.getElementById("clr").onclick = e => {e.preventDefault(); select(null);};
}
function list(){
  const r = D.reps[rep];
  document.getElementById("list").innerHTML = [...r.clusters].sort((a,b)=>b.size-a.size).map(c =>
    `<div data-c="${c.cluster}" class="${c.cluster===sel?"on":""}"><span class="dot" style="background:${PAL[c.cluster%20]}"></span>
     <span><b>${c.cluster}</b> · ${esc(c.keywords.slice(0,4).join(", "))} <span class="muted">(${c.size})</span></span></div>`).join("");
  document.querySelectorAll("#list div").forEach(d => d.onclick = () => select(+d.dataset.c));
}
function select(c){sel = (c===sel)?null:c; draw(); detail(); list();}
function metrics(){
  document.getElementById("metrics").innerHTML = `<div style="overflow-x:auto"><table class="m"><tr><th>Representation</th><th>Algorithm</th><th>NMI</th><th>ARI</th><th>Pairwise F1</th><th>Purity</th><th>Silhouette</th><th>P@10</th></tr>` +
   D.metrics.map(m=>`<tr><td>${REP[m.rep]}</td><td>${ALG[m.alg]}</td><td>${m.nmi}</td><td>${m.ari}</td><td>${m.pair_f1}</td><td>${m.purity}</td><td>${m.silhouette}</td><td>${m.p10}</td></tr>`).join("") + `</table></div>`;
}
function nearest(e){
  const b = cv.getBoundingClientRect(), x = e.clientX-b.left, y = e.clientY-b.top;
  let best=-1, bd=64;
  for (let i=0;i<px.length;i++){const d=(px[i]-x)**2+(py[i]-y)**2; if(d<bd){bd=d;best=i;}}
  return [best,x,y];
}
cv.addEventListener("mousemove", e => {
  const [i,x,y] = nearest(e); hover = i; draw();
  if (i<0){tip.style.display="none";return;}
  const r = D.reps[rep];
  tip.innerHTML = `<b>Cluster ${r.cluster[i]}</b> · <span class="muted">${esc(D.topics[D.topic[i]])}</span><br>${esc(D.snippet[i]||"(empty after cleaning)")}…`;
  tip.style.display="block";
  tip.style.left = Math.min(x+12, cv.clientWidth-310)+"px"; tip.style.top = (y+12)+"px";
});
cv.addEventListener("mouseleave", () => {hover=-1; tip.style.display="none"; draw();});
cv.addEventListener("click", e => {const [i] = nearest(e); if(i>=0) select(D.reps[rep].cluster[i]);});
function seg(id, fn){document.querySelectorAll(`#${id} button`).forEach(b => b.onclick = () => {
  document.querySelectorAll(`#${id} button`).forEach(x=>x.classList.toggle("on", x===b)); fn(b.dataset.v);});}
seg("repSeg", v => {rep=v; sel=null; layout(); draw(); detail(); list();});
seg("colSeg", v => {colourBy=v; draw();});
addEventListener("resize", () => {layout(); draw();});
layout(); draw(); detail(); list(); metrics();
</script></body></html>
"""

if __name__ == "__main__":
    main()
