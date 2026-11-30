<div align="center">

# Comparing TF-IDF and Transformer Embeddings for Document Clustering

### Document Clustering, Summarization & Visualization on 20 Newsgroups

**CSE 573 · Semantic Web Mining · Fall 2026**<br>
Arizona State University · Prof. Hasan Davulcu<br>
**Group 9**

</div>

---

## Team

| Member | Role |
|:--|:--|
| Lakshmi Chandana Koyya | Data collection, preprocessing, retrieval evaluation |
| Leo Masini Aleman | TF-IDF + LSA, K-Means, RAG demo |
| Nithyashree Ravikumar | Clustering evaluation, UMAP / t-SNE visualization |
| Shri Nithya Manjunatha | SBERT embeddings, agglomerative clustering |

---

## Contents
1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Methods](#methods)
4. [Repository Structure](#repository-structure)
5. [How to Run](#how-to-run)
6. [Preliminary Results](#preliminary-results)
7. [Project Plan](#project-plan)

---

## Overview

We compare a classical pipeline (**TF-IDF + LSA**) with a transformer pipeline (**Sentence-BERT, `all-MiniLM-L6-v2`**) for clustering unlabeled documents, then summarize and visualize the clusters.

> **Research question:** Do transformer embeddings give better clusters than TF-IDF on 20 Newsgroups, and are they worth the extra cost?

---

## Dataset

| Property | Value |
|:--|:--|
| Corpus | 20 Newsgroups (by-date version) |
| Size | 18,846 posts |
| Topics | 20 newsgroups, about 940 posts each |
| Text versions | **Raw** (as provided) and **Cleaned** (headers, signatures, quoted replies removed) |
| Labels | Used only for evaluation |

---

## Methods

| Stage | Approach |
|:--|:--|
| Representation | TF-IDF + LSA (100-d) vs SBERT ([`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), 384-d, zero-shot) |
| Clustering | K-Means++ (5 seeds) and Agglomerative (Ward) |
| Choosing k | Elbow, dendrogram gap, silhouette, plus fixed k = 20 |
| Summarization | c-TF-IDF keywords and extractive summaries |
| Visualization | UMAP maps, cluster × topic heatmap, HTML Cluster Explorer |
| Stretch goal | Grounded RAG demo (`CODE/rag_demo.py`: FAISS/NumPy + SBERT vs TF-IDF+LSA + optional Cross-Encoder reranking + ASU Voyager / OpenAI-compatible LLM) |

---

## Repository Structure

```
├── CODE/
│   ├── config.py        paths, seeds, k grid, model names
│   ├── preprocess.py    Phase 01: load 20NG, build aligned raw + cleaned text
│   ├── embed.py         Phase 02: TF-IDF + LSA (100-d) and SBERT (384-d) vectors
│   ├── cluster.py       Phase 03: k-selection (elbow / silhouette / Ward gap), K-Means x 5 seeds, Ward
│   ├── evaluate.py      Phase 04: Purity, NMI, ARI, pairwise P/R/F1, silhouette, P@10, robustness, cost
│   ├── summarize.py     c-TF-IDF keywords + extractive summaries per cluster
│   ├── figures.py       UMAP maps, heatmap, metric / k-selection / runtime charts
│   ├── dashboard.py     self-contained HTML Cluster Explorer
│   ├── rag_demo.py      lean RAG demo (CLI + FastAPI web UI, SBERT vs TF-IDF+LSA)
│   ├── utils.py         runtime + memory logging
│   └── run_all.sh       runs everything in order
├── DATA/
│   └── README.md        dataset description, download and preprocessing steps
├── EVALUATIONS/
│   ├── results/         CSV / JSON results of all 16 setups (see EVALUATIONS/README.md)
│   ├── figures/         PNG charts used in the slides
│   └── dashboard/       cluster_explorer.html (open in any browser)
├── contexts/            per-member notes for AI coding assistants
├── requirements.txt
├── requirements-rag.txt optional RAG demo packages (faiss-cpu, openai, fastapi, uvicorn)
└── README.md
```

---

## How to Run

Tested with Python 3.11 and 3.14.

```bash
pip install -r requirements.txt
bash CODE/run_all.sh
```

On first run the script downloads 20 Newsgroups (about 14 MB) through scikit-learn,
the `all-MiniLM-L6-v2` model (about 90 MB) and WordNet. On an Apple-silicon laptop
the full pipeline takes about 10 minutes (SBERT encoding is about 3.5 minutes of that).
Every step can also be run on its own, e.g. `cd CODE && python evaluate.py`.

**Experimental design:** 2 representations × 2 text versions × 2 algorithms × 2 k choices = **16 setups**.
K-Means uses 5 fixed seeds (mean ± std). Ward is deterministic. The *selected k*
is the best cosine silhouette (K-Means) or the largest dendrogram merge gap (Ward), over k = 5…40.

---

## Preliminary Results

*All 18,846 posts · cleaned text · k = 20 · K-Means mean ± std over 5 seeds · Ward single run*

| Representation | Algorithm | NMI | ARI | Pairwise F1 | Purity | Precision@10 |
|:--|:--|:--:|:--:|:--:|:--:|:--:|
| **SBERT** | K-Means | **0.505 ± 0.010** | **0.341 ± 0.018** | **0.376 ± 0.017** | **0.520 ± 0.015** | **0.646** |
| **SBERT** | Ward | 0.505 | 0.310 | 0.350 | 0.518 | 0.646 |
| TF-IDF + LSA | K-Means | 0.404 ± 0.026 | 0.201 ± 0.013 | 0.250 ± 0.011 | 0.424 ± 0.029 | 0.498 |
| TF-IDF + LSA | Ward | 0.345 | 0.107 | 0.170 | 0.341 | 0.498 |

**Robustness: drop in NMI from raw to cleaned text (K-Means, k = 20)**

| Representation | NMI raw | NMI cleaned | Drop | P@10 drop |
|:--|:--:|:--:|:--:|:--:|
| SBERT | 0.588 | 0.505 | **14%** | **16%** |
| TF-IDF + LSA | 0.516 | 0.404 | 22% | 29% |

**Cost (cleaned text)**

| | Embedding time | Dim | K-Means fit (k = 20) |
|:--|:--:|:--:|:--:|
| TF-IDF + LSA | 2.5 s | 100 | 0.2 s |
| SBERT | 89 s (Apple MPS GPU) | 384 | 0.9 s |

**Key findings**
- SBERT beats TF-IDF + LSA on every label-based metric (NMI, ARI, F1, purity) and on Precision@10, with both K-Means and Ward.
- SBERT depends less on e-mail headers and signatures: removing them costs it 14% NMI, against 22% for TF-IDF + LSA.
- Ward works almost as well as K-Means on SBERT, but much worse on TF-IDF + LSA (ARI 0.11 vs 0.20).
- The automatic k-selection methods disagree: silhouette picks 31–40 clusters and the Ward merge gap picks 5–9. Neither recovers the true 20, so we report k = 20 as the headline.
- SBERT puts the 518 posts that are empty after cleaning into a cluster of their own. TF-IDF + LSA mixes them into a large catch-all cluster.
- Error analysis: closely related topics (IBM vs Mac hardware) share a cluster about 28–33% of the time with either representation, while unrelated topics (forsale vs religion) almost never do (SBERT 0.5%, TF-IDF 2.1%).
- Cost: SBERT is about **35× slower** to embed. Clustering time is similar.

Full tables are in [`EVALUATIONS/results`](EVALUATIONS/results), charts in [`EVALUATIONS/figures`](EVALUATIONS/figures).

### Visualization

| | |
|:--:|:--:|
| ![metrics](EVALUATIONS/figures/1_metrics_k20_cleaned.png) | ![robustness](EVALUATIONS/figures/2_robustness_raw_vs_cleaned.png) |
| ![umap](EVALUATIONS/figures/4_umap_clusters.png) | ![heatmap](EVALUATIONS/figures/6_cluster_topic_heatmap.png) |

**Cluster Explorer:** download and open
[`EVALUATIONS/dashboard/cluster_explorer.html`](EVALUATIONS/dashboard/cluster_explorer.html)
in a browser. It shows UMAP maps for both representations. You can switch the colouring between cluster and true topic, hover a point to read the post, and click a cluster to see its c-TF-IDF keywords, extractive summary and topic mix.

---

## Project Plan

| Dates | Phase | Owner(s) |
|:--|:--|:--|
| Nov 9 | Data gathering & preprocessing | Chandana · All |
| Nov 10–16 | Representations (TF-IDF, SBERT) | Leo · Shri Nithya |
| Nov 17–23 | Clustering & choosing k | Leo · Shri Nithya |
| Nov 24–30 | Evaluation | Nithyashree · Chandana |
| Dec 1–9 | Visualization, RAG demo, final report | All |


---

## References

- Reimers, N. and Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084)
- [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) model card, Sentence-Transformers on Hugging Face