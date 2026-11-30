<div align="center">

# Comparing TF-IDF and Transformer Embeddings for Document Clustering

### Document Clustering, Summarization & Visualization on 20 Newsgroups

**CSE 573 · Semantic Web Mining · Fall 2026**<br>
Arizona State University · Prof. Hasan Davulcu<br>
**Group 9**

</div>

---

## 👥 Team

| Member | Role |
|:--|:--|
| Lakshmi Chandana Koyya | Data collection, preprocessing, retrieval evaluation |
| Leo Masini Aleman | TF-IDF + LSA, K-Means, RAG demo |
| Nithyashree Ravikumar | Clustering evaluation, UMAP / t-SNE visualization |
| Shri Nithya Manjunatha | SBERT embeddings, agglomerative clustering |

---

## 📑 Contents
1. [Overview](#-overview)
2. [Dataset](#-dataset)
3. [Methods](#-methods)
4. [Repository Structure](#-repository-structure)
5. [How to Run](#-how-to-run)
6. [Preliminary Results](#-preliminary-results)
7. [Project Plan](#-project-plan)

---

## 🔍 Overview

We compare a classical pipeline (**TF-IDF + LSA**) with a transformer pipeline (**Sentence-BERT, `all-MiniLM-L6-v2`**) for clustering unlabeled documents, then summarize and visualize the clusters.

> **Research question:** Do transformer embeddings give better clusters than TF-IDF on 20 Newsgroups, and are they worth the extra cost?

---

## 📚 Dataset

| Property | Value |
|:--|:--|
| Corpus | 20 Newsgroups (by-date version) |
| Size | 18,846 posts |
| Topics | 20 newsgroups, about 940 posts each |
| Text versions | **Raw** (as provided) and **Cleaned** (headers, signatures, quoted replies removed) |
| Labels | Used only for evaluation |

---

## ⚙️ Methods

| Stage | Approach |
|:--|:--|
| Representation | TF-IDF + LSA (100-d) vs SBERT (384-d, zero-shot) |
| Clustering | K-Means++ (5 seeds) and Agglomerative (Ward) |
| Choosing k | Elbow, dendrogram gap, silhouette, plus fixed k = 20 |
| Summarization | c-TF-IDF keywords and extractive summaries |
| Visualization | UMAP maps, cluster × topic heatmap, HTML Cluster Explorer |
| Stretch goal | RAG demo through ASU Voyager |

---

## 📁 Repository Structure

```
├── CODE/          Pipeline scripts (embed, analyze, figs, dash, run_all.sh)
├── DATA/          Dataset download and preprocessing instructions
├── EVALUATIONS/   Results (JSON/CSV), figures, interactive dashboard
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
bash CODE/run_all.sh
```

---

## 📊 Preliminary Results

*Cleaned text · k = 20 · 11,314 posts · K-Means averaged over 5 seeds*

| Representation | NMI | ARI | Pairwise F1 | Precision@10 |
|:--|:--:|:--:|:--:|:--:|
| **SBERT** | **0.53** | **0.36** | **0.40** | **0.64** |
| TF-IDF + LSA | 0.40 | 0.20 | 0.25 | 0.48 |

**Key findings**
- SBERT beats TF-IDF + LSA on every label metric.
- SBERT depends less on e-mail headers: NMI drops 12% after cleaning, vs 23% for TF-IDF.
- SBERT takes about 42× more compute time.

---

## 🗓️ Project Plan

| Dates | Phase | Owner(s) |
|:--|:--|:--|
| Nov 9 | Data gathering & preprocessing | Chandana · All |
| Nov 10–16 | Representations (TF-IDF, SBERT) | Leo · Shri Nithya |
| Nov 17–23 | Clustering & choosing k | Leo · Shri Nithya |
| Nov 24–30 | Evaluation | Nithyashree · Chandana |
| Dec 1–9 | Visualization, RAG demo, final report | All |
