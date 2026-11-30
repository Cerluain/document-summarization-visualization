"""Lean RAG demo over 20 Newsgroups (cleaned text).

Combines the project's winning SBERT embeddings (all-MiniLM-L6-v2) with an
optional side-by-side TF-IDF + LSA baseline, FAISS exact cosine retrieval
(with NumPy fallback), optional Cross-Encoder reranking, and an OpenAI-
compatible LLM client (ASU Voyager, OpenAI, Ollama, or offline extractive
fallback).

Usage:
  python CODE/rag_demo.py --prepare                 # if DATA/ isn't built yet
  python CODE/rag_demo.py -q "How do graphics cards handle 3D acceleration?"
  python CODE/rag_demo.py -q "car engine maintenance" --compare --rerank
  python CODE/rag_demo.py --interactive
  python CODE/rag_demo.py --serve --port 8000
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config as C  # noqa: E402

try:
    import faiss  # type: ignore
except ImportError:
    faiss = None

try:
    from openai import OpenAI  # type: ignore
except ImportError:
    OpenAI = None

TOKEN_RE = re.compile(r"[a-z][a-z]+")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MIN_DOC_CHARS = 20
MAX_CONTEXT_CHARS = 900

SAMPLE_QUERIES = [
    "Why are some people worried about government encryption and the Clipper chip?",
    "How can I improve 3D graphics or X11 performance on a PC?",
    "What causes knocking or rough idling in a car engine?",
    "What are the arguments around gun control and self-defense?",
    "How do space shuttle missions or satellite orbits work?",
]

SYSTEM_PROMPT = (
    "You are a precise research assistant answering questions from the 20 Newsgroups corpus.\n"
    "Rules:\n"
    "1. Answer ONLY using facts stated in the retrieved documents below.\n"
    "2. Cite supporting documents inline as [Doc #<id>] (e.g. [Doc #412]).\n"
    "3. If the retrieved documents do not contain enough evidence, say so explicitly.\n"
    "4. Keep the answer concise, clear, and well-structured."
)


@dataclass
class RetrievedDoc:
    rank: int
    doc_id: int
    score: float
    rerank_score: float | None
    topic: str
    snippet: str
    text: str


@dataclass
class LLMConfig:
    provider: str
    model: str
    base_url: str | None
    api_key: str | None


def resolve_llm_config(model_override: str | None = None, no_llm: bool = False) -> LLMConfig:
    if no_llm or OpenAI is None:
        reason = "disabled (--no-llm)" if no_llm else "openai package not installed"
        return LLMConfig(provider=f"extractive ({reason})", model="none", base_url=None, api_key=None)
    if key := os.getenv("VOYAGER_API_KEY"):
        return LLMConfig(
            provider="ASU Voyager",
            model=model_override or os.getenv("VOYAGER_MODEL", "gpt-4o-mini"),
            base_url=os.getenv("VOYAGER_BASE_URL", "https://api.openai.com/v1"),
            api_key=key,
        )
    if key := os.getenv("OPENAI_API_KEY"):
        return LLMConfig(
            provider="OpenAI-compatible",
            model=model_override or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            api_key=key,
        )
    if ollama_model := os.getenv("OLLAMA_MODEL"):
        return LLMConfig(
            provider="Ollama (local)",
            model=model_override or ollama_model,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key="ollama",
        )
    return LLMConfig(provider="extractive (no API key set)", model="none", base_url=None, api_key=None)


def make_tfidf_analyzer():
    import nltk
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    from nltk.stem import WordNetLemmatizer

    lem = WordNetLemmatizer()
    cache: dict[str, str] = {}

    def analyze(doc: str) -> list[str]:
        out: list[str] = []
        for tok in TOKEN_RE.findall(doc.lower()):
            if tok in ENGLISH_STOP_WORDS:
                continue
            if tok not in cache:
                cache[tok] = lem.lemmatize(tok)
            out.append(cache[tok])
        return out

    return analyze


def _fit_tfidf_lsa(texts: list[str]) -> tuple[TfidfVectorizer, TruncatedSVD, np.ndarray]:
    vec = TfidfVectorizer(
        analyzer=make_tfidf_analyzer(),
        max_features=C.TFIDF_MAX_FEATURES,
        min_df=C.TFIDF_MIN_DF,
        max_df=C.TFIDF_MAX_DF,
        sublinear_tf=True,
    )
    X = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=C.LSA_DIM, random_state=C.RANDOM_STATE)
    Z = normalize(svd.fit_transform(X)).astype(np.float32)
    return vec, svd, Z


def prepare_data(reps: tuple[str, ...] = ("sbert", "tfidf_lsa")) -> None:
    """Cross-platform bootstrap for DATA/processed and cleaned embeddings."""
    docs_path = C.PROCESSED_DIR / "docs.jsonl"
    labels_path = C.PROCESSED_DIR / "labels.csv"
    if not (docs_path.exists() and labels_path.exists()):
        from sklearn.datasets import fetch_20newsgroups

        print("Preparing 20 Newsgroups (raw + cleaned) ...")
        raw_ds = fetch_20newsgroups(subset="all", shuffle=False)
        cln_ds = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes"), shuffle=False)
        cleaned = [t.strip() for t in cln_ds.data]
        df = pd.DataFrame({"doc_id": np.arange(len(raw_ds.data)), "raw": raw_ds.data, "cleaned": cleaned})
        df.to_json(docs_path, orient="records", lines=True)
        pd.DataFrame({
            "doc_id": df.doc_id,
            "label": raw_ds.target,
            "topic": [raw_ds.target_names[i] for i in raw_ds.target],
        }).to_csv(labels_path, index=False)

    docs = pd.read_json(docs_path, lines=True)
    texts = docs["cleaned"].fillna("").tolist()

    if "sbert" in reps and not C.emb_path("sbert", "cleaned").exists():
        from sentence_transformers import SentenceTransformer

        print(f"Encoding cleaned corpus with {C.SBERT_MODEL} ...")
        model = SentenceTransformer(C.SBERT_MODEL)
        Z = model.encode(
            texts,
            batch_size=C.SBERT_BATCH,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        np.save(C.emb_path("sbert", "cleaned"), Z)

    if "tfidf_lsa" in reps and not C.emb_path("tfidf_lsa", "cleaned").exists():
        print("Encoding cleaned corpus with TF-IDF + LSA ...")
        _, _, Z = _fit_tfidf_lsa(texts)
        np.save(C.emb_path("tfidf_lsa", "cleaned"), Z)


class VectorIndex:
    """Exact inner-product (cosine on L2-normalized vectors) via FAISS or NumPy."""

    def __init__(self, matrix: np.ndarray):
        self.matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        if faiss is not None:
            self.backend = "faiss.IndexFlatIP"
            self._index = faiss.IndexFlatIP(self.matrix.shape[1])
            self._index.add(self.matrix)
        else:
            self.backend = "numpy"
            self._index = None

    def search(self, query_vec: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        if self._index is not None:
            scores, ids = self._index.search(q, top_k)
            return scores[0], ids[0]
        sims = (self.matrix @ q[0]).ravel()
        k = min(top_k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return sims[top], top


class RagEngine:
    """Lazy-loading RAG engine supporting SBERT, TF-IDF+LSA, reranking, and LLM generation."""

    def __init__(self):
        docs_path = C.PROCESSED_DIR / "docs.jsonl"
        labels_path = C.PROCESSED_DIR / "labels.csv"
        if not (docs_path.exists() and labels_path.exists() and C.emb_path("sbert", "cleaned").exists()):
            raise FileNotFoundError(
                "Missing DATA/processed or DATA/embeddings/sbert_cleaned.npy. "
                "Run `python CODE/rag_demo.py --prepare` (or `bash CODE/run_all.sh`) first."
            )
        docs = pd.read_json(docs_path, lines=True)
        labels = pd.read_csv(labels_path)
        self.texts = docs["cleaned"].fillna("").tolist()
        self.topics = labels["topic"].tolist()
        # Exclude posts that became empty after removing headers/footers/quotes
        self.valid_ids = np.array([i for i, t in enumerate(self.texts) if len(t.strip()) >= MIN_DOC_CHARS])
        self._indices: dict[str, VectorIndex] = {}
        self._sbert = None
        self._reranker = None
        self._tfidf_pipe: tuple[TfidfVectorizer, TruncatedSVD] | None = None

    def _get_index(self, rep: Literal["sbert", "tfidf_lsa"]) -> VectorIndex:
        if rep not in self._indices:
            path = C.emb_path(rep, "cleaned")
            if not path.exists():
                prepare_data((rep,))
            X = np.load(path)[self.valid_ids]
            self._indices[rep] = VectorIndex(X)
        return self._indices[rep]

    def _encode_query(self, query: str, rep: Literal["sbert", "tfidf_lsa"]) -> np.ndarray:
        if rep == "sbert":
            if self._sbert is None:
                from sentence_transformers import SentenceTransformer

                self._sbert = SentenceTransformer(C.SBERT_MODEL)
            return self._sbert.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)

        if self._tfidf_pipe is None:
            vec, svd, _ = _fit_tfidf_lsa(self.texts)
            self._tfidf_pipe = (vec, svd)
        vec, svd = self._tfidf_pipe
        return normalize(svd.transform(vec.transform([query])))[0].astype(np.float32)

    def retrieve(
        self,
        query: str,
        rep: Literal["sbert", "tfidf_lsa"] = "sbert",
        top_k: int = 5,
        rerank: bool = False,
    ) -> tuple[list[RetrievedDoc], dict]:
        t0 = time.perf_counter()
        idx = self._get_index(rep)
        q_vec = self._encode_query(query, rep)
        fetch_k = max(top_k * 4, 20) if rerank else top_k
        scores, positions = idx.search(q_vec, fetch_k)

        candidates: list[RetrievedDoc] = []
        for rank, (pos, score) in enumerate(zip(positions, scores), start=1):
            doc_id = int(self.valid_ids[int(pos)])
            full = " ".join(self.texts[doc_id].split())
            candidates.append(
                RetrievedDoc(
                    rank=rank,
                    doc_id=doc_id,
                    score=round(float(score), 4),
                    rerank_score=None,
                    topic=self.topics[doc_id],
                    snippet=full[:240] + ("..." if len(full) > 240 else ""),
                    text=full[:MAX_CONTEXT_CHARS],
                )
            )

        if rerank and candidates:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder(RERANKER_MODEL)
            pairs = [(query, d.text) for d in candidates]
            r_scores = self._reranker.predict(pairs)
            for d, rs in zip(candidates, r_scores):
                d.rerank_score = round(float(rs), 4)
            candidates.sort(key=lambda d: d.rerank_score or 0.0, reverse=True)

        results = candidates[:top_k]
        for rank, d in enumerate(results, start=1):
            d.rank = rank

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        meta = {
            "representation": rep,
            "backend": idx.backend,
            "reranked": rerank,
            "retrieval_ms": elapsed_ms,
            "unique_topics": len({d.topic for d in results}),
        }
        return results, meta

    def generate(
        self,
        query: str,
        docs: list[RetrievedDoc],
        llm_cfg: LLMConfig,
    ) -> tuple[str, dict]:
        t0 = time.perf_counter()
        if llm_cfg.api_key and OpenAI is not None:
            context = "\n\n".join(
                f"[Doc #{d.doc_id}] (cosine={d.score:.3f}):\n{d.text}" for d in docs
            )
            client = OpenAI(api_key=llm_cfg.api_key, base_url=llm_cfg.base_url)
            resp = client.chat.completions.create(
                model=llm_cfg.model,
                temperature=0.2,
                max_tokens=450,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Question: {query}\n\nRetrieved Documents:\n{context}"},
                ],
            )
            answer = (resp.choices[0].message.content or "").strip()
        else:
            answer = _extractive_fallback(query, docs)

        return answer, {
            "provider": llm_cfg.provider,
            "model": llm_cfg.model,
            "generation_ms": round((time.perf_counter() - t0) * 1000, 1),
        }


def _extractive_fallback(query: str, docs: list[RetrievedDoc]) -> str:
    """Grounded sentence-level summary when no LLM API key is configured."""
    q_terms = {t for t in TOKEN_RE.findall(query.lower()) if t not in ENGLISH_STOP_WORDS}
    scored: list[tuple[float, int, str]] = []
    for d in docs:
        for s in SENT_SPLIT.split(d.text):
            s = " ".join(s.split())
            if not 6 <= len(s.split()) <= 45:
                continue
            s_terms = set(TOKEN_RE.findall(s.lower()))
            overlap = len(q_terms & s_terms) / max(len(q_terms), 1)
            scored.append((0.6 * d.score + 0.4 * overlap, d.doc_id, s))
    scored.sort(key=lambda x: -x[0])
    seen, lines = set(), []
    for _, doc_id, sent in scored:
        key = sent.lower()
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- {sent} [Doc #{doc_id}]")
        if len(lines) == 4:
            break
    if not lines:
        return "No clear extractive sentences found in the top retrieved posts."
    return (
        "Extractive grounded summary (set VOYAGER_API_KEY or OPENAI_API_KEY for full LLM synthesis):\n"
        + "\n".join(lines)
    )


def create_app(engine: RagEngine, llm_cfg: LLMConfig):
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field

    app = FastAPI(title="20 Newsgroups Lean RAG Demo", version="1.0")

    class QueryRequest(BaseModel):
        query: str = Field(..., min_length=2, max_length=500)
        rep: Literal["sbert", "tfidf_lsa", "compare"] = "sbert"
        top_k: int = Field(5, ge=1, le=15)
        rerank: bool = False

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "docs_indexed": int(len(engine.valid_ids)),
            "faiss_available": faiss is not None,
            "llm_provider": llm_cfg.provider,
            "llm_model": llm_cfg.model,
        }

    @app.post("/api/query")
    def run_query(req: QueryRequest):
        if req.rep == "compare":
            sbert_docs, sbert_meta = engine.retrieve(req.query, "sbert", req.top_k, req.rerank)
            tfidf_docs, tfidf_meta = engine.retrieve(req.query, "tfidf_lsa", req.top_k, req.rerank)
            answer, gen_meta = engine.generate(req.query, sbert_docs, llm_cfg)
            return {
                "query": req.query,
                "mode": "compare",
                "answer": answer,
                "generation": gen_meta,
                "results": {
                    "sbert": {"meta": sbert_meta, "docs": [asdict(d) for d in sbert_docs]},
                    "tfidf_lsa": {"meta": tfidf_meta, "docs": [asdict(d) for d in tfidf_docs]},
                },
            }

        docs, ret_meta = engine.retrieve(req.query, req.rep, req.top_k, req.rerank)
        answer, gen_meta = engine.generate(req.query, docs, llm_cfg)
        return {
            "query": req.query,
            "mode": req.rep,
            "answer": answer,
            "generation": gen_meta,
            "results": {req.rep: {"meta": ret_meta, "docs": [asdict(d) for d in docs]}},
        }

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML_UI.replace("__PROVIDER__", f"{llm_cfg.provider} ({llm_cfg.model})")

    return app


HTML_UI = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>20 Newsgroups · Lean RAG Demo</title>
<style>
:root{--bg:#f7f7f5;--panel:#fff;--ink:#1d1d1f;--muted:#6b6b70;--line:#e2e2e0;--accent:#2a6fdb;--chip:#eef3fc}
@media(prefers-color-scheme:dark){:root{--bg:#141416;--panel:#1d1d20;--ink:#ececee;--muted:#9a9aa2;--line:#2e2e33;--accent:#6ea0ff;--chip:#222c3c}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
.wrap{max-width:1120px;margin:0 auto;padding:20px}
header{border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:16px}
h1{font-size:20px;margin:0 0 4px}
.muted{color:var(--muted);font-size:12.5px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:14px}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
input[type=text]{flex:1;min-width:260px;padding:10px 12px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink);font:inherit}
select,button{padding:9px 12px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--ink);font:inherit;cursor:pointer}
button.primary{background:var(--accent);color:#fff;border-color:var(--accent);font-weight:600}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{background:var(--chip);border:1px solid var(--line);border-radius:999px;padding:4px 10px;font-size:12px;cursor:pointer}
.grid{display:grid;grid-template-columns:1fr;gap:14px}
.grid.two{grid-template-columns:1fr 1fr}
@media(max-width:850px){.grid.two{grid-template-columns:1fr}}
.doc{border-top:1px solid var(--line);padding-top:10px;margin-top:10px}
.badge{display:inline-block;background:var(--chip);border-radius:6px;padding:1px 7px;font-size:11.5px;margin-right:6px}
pre{white-space:pre-wrap;font:inherit;margin:6px 0 0}
</style></head><body><div class="wrap">
<header>
  <h1>20 Newsgroups · Lean RAG Demo</h1>
  <div class="muted">Group 9 · CSE 573 · Retrieval: SBERT (<code>all-MiniLM-L6-v2</code>) vs TF-IDF + LSA · Generator: __PROVIDER__ · <a href="/docs">OpenAPI</a></div>
</header>
<div class="card">
  <div class="row">
    <input id="q" type="text" placeholder="Ask a question about topics in 20 Newsgroups...">
    <select id="rep"><option value="sbert">SBERT (winner)</option><option value="compare">Compare: SBERT vs TF-IDF+LSA</option><option value="tfidf_lsa">TF-IDF + LSA</option></select>
    <select id="k"><option value="3">Top 3</option><option value="5" selected>Top 5</option><option value="8">Top 8</option></select>
    <label class="muted"><input id="rerank" type="checkbox"> Rerank (Cross-Encoder)</label>
    <button class="primary" onclick="ask()">Ask</button>
  </div>
  <div class="chips" id="samples"></div>
</div>
<div id="out"></div>
</div>
<script>
const SAMPLES = [
  "Why are people worried about the Clipper chip and government encryption?",
  "How can I improve 3D graphics or X11 performance on a PC?",
  "What causes knocking or rough idling in a car engine?",
  "What are the arguments around gun control and self-defense?"
];
document.getElementById("samples").innerHTML = SAMPLES.map(s => `<span class="chip" onclick="pick(this.textContent)">${s}</span>`).join("");
function pick(t){document.getElementById("q").value=t; ask();}
document.getElementById("q").addEventListener("keydown", e => {if(e.key==="Enter") ask();});
function esc(s){return String(s).replace(/[&<>"]/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
async function ask(){
  const query = document.getElementById("q").value.trim();
  if(!query) return;
  const out = document.getElementById("out");
  out.innerHTML = `<div class="card muted">Retrieving &amp; generating...</div>`;
  const res = await fetch("/api/query", {
    method:"POST", headers:{"Content-Type":"application/json"},
    body: JSON.stringify({
      query, rep: document.getElementById("rep").value,
      top_k: +document.getElementById("k").value,
      rerank: document.getElementById("rerank").checked
    })
  });
  const d = await res.json();
  const cols = Object.entries(d.results);
  out.innerHTML = `
    <div class="card"><strong>Grounded Answer</strong> <span class="muted">(${esc(d.generation.provider)} · ${d.generation.generation_ms} ms)</span><pre>${esc(d.answer)}</pre></div>
    <div class="grid ${cols.length>1?'two':''}">${cols.map(([name, block]) => `
      <div class="card">
        <strong>${name==="sbert"?"SBERT (all-MiniLM-L6-v2)":"TF-IDF + LSA (100-d)"}</strong>
        <div class="muted">${block.meta.backend} · ${block.meta.retrieval_ms} ms · ${block.meta.unique_topics} true topics in top-k</div>
        ${block.docs.map(doc => `
          <div class="doc">
            <div><span class="badge">#${doc.rank} · Doc #${doc.doc_id}</span><span class="badge">cos ${doc.score}</span>${doc.rerank_score!==null?`<span class="badge">rerank ${doc.rerank_score}</span>`:""}<span class="badge">${esc(doc.topic)}</span></div>
            <div style="margin-top:5px">${esc(doc.snippet)}</div>
          </div>`).join("")}
      </div>`).join("")}</div>`;
}
</script></body></html>"""


def _print_turn(engine: RagEngine, llm_cfg: LLMConfig, query: str, rep: str, top_k: int, rerank: bool, compare: bool):
    reps: list[Literal["sbert", "tfidf_lsa"]] = ["sbert", "tfidf_lsa"] if compare else [rep]  # type: ignore[list-item]
    primary_docs: list[RetrievedDoc] = []
    for r in reps:
        docs, meta = engine.retrieve(query, r, top_k=top_k, rerank=rerank)
        if not primary_docs:
            primary_docs = docs
        print(f"\n=== {r.upper()} ({meta['backend']}, {meta['retrieval_ms']} ms, {meta['unique_topics']} topics) ===")
        for d in docs:
            rr = f" | rerank={d.rerank_score:.3f}" if d.rerank_score is not None else ""
            print(f"  [{d.rank}] Doc #{d.doc_id} | cos={d.score:.3f}{rr} | topic={d.topic}")
            print(f"      {d.snippet}")

    answer, gen_meta = engine.generate(query, primary_docs, llm_cfg)
    print(f"\n=== ANSWER ({gen_meta['provider']}, model={gen_meta['model']}, {gen_meta['generation_ms']} ms) ===")
    print(answer)


def main():
    ap = argparse.ArgumentParser(description="Lean RAG demo for 20 Newsgroups.")
    ap.add_argument("-q", "--query", help="Run a single query and exit.")
    ap.add_argument("--rep", choices=["sbert", "tfidf_lsa"], default="sbert", help="Retrieval representation.")
    ap.add_argument("--top-k", type=int, default=5, help="Number of documents to retrieve.")
    ap.add_argument("--rerank", action="store_true", help="Rerank candidates with a Cross-Encoder.")
    ap.add_argument("--compare", action="store_true", help="Compare SBERT vs TF-IDF+LSA retrieval side-by-side.")
    ap.add_argument("--model", help="Override LLM model name.")
    ap.add_argument("--no-llm", action="store_true", help="Use offline extractive summary instead of calling an LLM.")
    ap.add_argument("--interactive", action="store_true", help="Start an interactive CLI loop.")
    ap.add_argument("--serve", action="store_true", help="Launch FastAPI web demo.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--prepare", action="store_true", help="Download 20NG and build cleaned embeddings if missing.")
    args = ap.parse_args()

    if args.prepare:
        prepare_data()
        if not (args.query or args.interactive or args.serve):
            return

    engine = RagEngine()
    llm_cfg = resolve_llm_config(model_override=args.model, no_llm=args.no_llm)

    if args.serve:
        import uvicorn

        app = create_app(engine, llm_cfg)
        uvicorn.run(app, host=args.host, port=args.port)
        return

    if args.query:
        _print_turn(engine, llm_cfg, args.query, args.rep, args.top_k, args.rerank, args.compare)
        return

    if args.interactive:
        print("20 Newsgroups Lean RAG (type 'exit' to quit). Sample queries:")
        for s in SAMPLE_QUERIES[:3]:
            print(f"  - {s}")
        while True:
            try:
                q = input("\nQuery> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in {"exit", "quit"}:
                break
            _print_turn(engine, llm_cfg, q, args.rep, args.top_k, args.rerank, args.compare)
        return

    ap.print_help()


if __name__ == "__main__":
    main()
