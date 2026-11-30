# From Sparse to Contextual
### Document Clustering, Summarization & Visualization on 20 Newsgroups

**CSE 573 Semantic Web Mining · Fall 2026 · Arizona State University · Prof. Hasan Davulcu**
**Group 9:** Lakshmi Chandana Koyya · Leo Masini Aleman · Nithyashree Ravikumar · Shri Nithya Manjunatha

We compare a classic sparse representation (**TF-IDF + LSA**) with a BERT-based one (**Sentence-BERT, `all-MiniLM-L6-v2`**) for clustering unlabeled text, then summarize each cluster and visualize the collection in an interactive Cluster Explorer.

> **Research question.** Do BERT-based sentence embeddings produce better clusters than TF-IDF + LSA on 20 Newsgroups, do they still win once e-mail headers are removed, and are they worth the extra cost?

## Repository layout
```
.
├── README.md
├── requirements.txt
├── CODE/          embed.py, analyze.py, figs.py, dash.py
├── DATA/          dataset description, download, preprocessing
└── EVALUATIONS/   results.json, profiles.json, dashboard.html, figures/
```

## System architecture
```
20 Newsgroups ─► Preprocess ─► Represent ─────────────► Cluster ─► Summarize ─► Visualize
(by-date)        raw/cleaned   • TF-IDF + LSA (100-d)    K-Means    c-TF-IDF     UMAP maps
                               • SBERT MiniLM (384-d)    Ward       keywords +   Cluster Explorer
                                                                    extractive   semantic search
                                              └──────► Evaluate (true labels used only here)
```

| Stage | What runs |
|---|---|
| TF-IDF + LSA (baseline) | Unigram TF-IDF (sublinear tf, min_df=5, max_df=0.5, stopwords) → Truncated SVD 100 dims → L2-normalized |
| Sentence-BERT | all-MiniLM-L6-v2, mean pooling → 384-d vector, first 256 tokens, no fine-tuning |
| Clustering | K-Means (k-means++, 5 seeds) and agglomerative Ward; k by elbow/silhouette and dendrogram gap; all setups also at k = 20 |
| Summarization | c-TF-IDF keywords; extractive summary from the 15 most central posts |
| Retrieval | Semantic search by cosine similarity |
| Visualization | UMAP maps, cluster × topic heatmap, HTML Cluster Explorer |

## Dataset
**20 Newsgroups (by-date):** 18,846 posts, 20 balanced newsgroups. Preliminary results use the **train split (11,314 posts)**. Two versions: **raw** (headers kept) and **cleaned** (headers, signatures, quoted replies removed).

## How to run
```bash
pip install -r requirements.txt
python CODE/embed.py .
python CODE/analyze.py .
python CODE/figs.py .
python CODE/dash.py .
```

## Evaluation
**Design:** Text (raw, cleaned) × Representation (TF-IDF+LSA, SBERT) × Algorithm (K-Means, Ward) × k (selected, 20) = 16 setups.
**Metrics:** Purity, pairwise Precision/Recall/F1, NMI, ARI, Silhouette, Precision@10, time and memory.

### Preliminary results (k = 20, 11,314 posts)
| Text | Representation | Algorithm | Purity | F1 | NMI | ARI | Silhouette | P@10 |
|---|---|---|---|---|---|---|---|---|
| Cleaned | SBERT | K-Means | **0.54** | **0.40** | **0.53** | **0.36** | 0.08 | **0.64** |
| Cleaned | SBERT | Ward | 0.48 | 0.33 | 0.50 | 0.29 | 0.05 | 0.64 |
| Cleaned | TF-IDF + LSA | K-Means | 0.42 | 0.25 | 0.40 | 0.20 | 0.09 | 0.48 |
| Cleaned | TF-IDF + LSA | Ward | 0.35 | 0.16 | 0.35 | 0.09 | 0.04 | 0.48 |
| Raw | SBERT | K-Means | **0.60** | **0.47** | **0.60** | **0.44** | 0.07 | **0.74** |
| Raw | SBERT | Ward | 0.57 | 0.43 | 0.59 | 0.40 | 0.05 | 0.74 |
| Raw | TF-IDF + LSA | K-Means | 0.51 | 0.35 | 0.52 | 0.31 | 0.12 | 0.67 |
| Raw | TF-IDF + LSA | Ward | 0.39 | 0.22 | 0.38 | 0.16 | 0.07 | 0.67 |

**Cost:** TF-IDF + LSA ~5 s; SBERT ~194 s on a 4-core CPU (~42× slower).

### Findings
- SBERT beats TF-IDF + LSA on every label metric (cleaned NMI 0.53 vs 0.40, ARI 0.36 vs 0.20).
- Better retrieval: Precision@10 0.64 vs 0.48.
- Less reliant on headers: removing them drops TF-IDF NMI 23%, SBERT only 12%.
- Silhouette is low for both (≤ 0.09), so k must be chosen from several signals.

## UI: Cluster Explorer
Open `EVALUATIONS/dashboard.html`: UMAP map by cluster, cluster cards (topic, purity, keywords, summary, central posts), metric tiles and semantic search.

## Project plan
| Dates | Task | Owner(s) | Status |
|---|---|---|---|
| Nov 9 | Data: load 20 Newsgroups, raw and cleaned text | Chandana · All | Done |
| Nov 10–16 | TF-IDF + LSA pipeline, SBERT embeddings | Leo · Shri Nithya | Done |
| Nov 17–23 | K-Means and Ward; elbow, dendrogram, silhouette | Leo · Shri Nithya | Done |
| Nov 24–30 | Evaluation metrics, time and memory | Nithyashree · Chandana | Preliminary |
| Dec 1–9 | UMAP plots, Streamlit explorer, final report | All | In progress |

## References
- Reimers & Gurevych (2019). Sentence-BERT. EMNLP.
- Deerwester et al. (1990). Latent Semantic Analysis. JASIS.
- McInnes et al. (2018). UMAP.
- Grootendorst (2022). BERTopic (c-TF-IDF).
