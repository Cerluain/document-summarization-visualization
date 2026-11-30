# Comparing TF-IDF and Transformer Embeddings for Document Clustering
**CSE 573 Semantic Web Mining · Fall 2026 · ASU · Group 9**
Lakshmi Chandana Koyya · Leo Masini Aleman · Nithyashree Ravikumar · Shri Nithya Manjunatha

## Overview
We compare a classical pipeline (**TF-IDF + LSA**) with a transformer pipeline (**Sentence-BERT, all-MiniLM-L6-v2**) for clustering unlabeled documents, then summarize and visualize the clusters.
**Research question:** Do transformer embeddings give better clusters than TF-IDF on 20 Newsgroups, and are they worth the extra cost?

## Dataset
20 Newsgroups (by-date): 18,846 posts across 20 topics. We test two versions of the text: raw, and cleaned (headers, signatures and quoted replies removed). The topic labels are used only for evaluation.

## Methods
- **Representations:** TF-IDF + LSA (100 dimensions) vs SBERT (384 dimensions, no fine-tuning)
- **Clustering:** K-Means++ (5 seeds) and agglomerative Ward; k chosen with the elbow method, the dendrogram and silhouette, plus a fixed k = 20
- **Summarization:** c-TF-IDF keywords and an extractive summary for each cluster
- **Visualization:** UMAP maps, a cluster × topic heatmap and an HTML Cluster Explorer
- **Stretch goal:** a RAG demo through ASU Voyager

## Repository
- `CODE/`: pipeline scripts (embed.py, analyze.py, figs.py, dash.py, run_all.sh)
- `DATA/`: how to download and preprocess the dataset
- `EVALUATIONS/`: results.json, results_summary.csv, figures, dashboard.html

## How to run
```bash
pip install -r requirements.txt
bash CODE/run_all.sh
```

## Preliminary results (cleaned text, k = 20, 11,314 posts)
| Representation | NMI | ARI | Pairwise F1 | Precision@10 |
|---|---|---|---|---|
| SBERT + K-Means | **0.53** | **0.36** | **0.40** | **0.64** |
| TF-IDF + LSA + K-Means | 0.40 | 0.20 | 0.25 | 0.48 |

SBERT wins on every metric and depends less on e-mail headers, but it takes about 42× longer to compute. Full results are in `EVALUATIONS/`.

## Project plan
Data and preprocessing (Nov 9) → representations (Nov 10–16) → clustering (Nov 17–23) → evaluation (Nov 24–30) → visualization, RAG demo and final report (Dec 1–9).
