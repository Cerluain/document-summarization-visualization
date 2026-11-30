# EVALUATIONS

`CODE/run_all.sh` regenerates everything in this folder.

## results/

| File | Contents |
|:--|:--|
| `summary_16_setups.csv` | **Main table.** One row per setup (rep × text × algorithm × k choice): mean and std of Purity, NMI, ARI, Pairwise P/R/F1, cosine silhouette, plus Precision@10 |
| `all_runs.csv` | Same metrics for every single run (each K-Means seed separately) |
| `headline.json` | Cleaned text, k = 20 summary as `mean ± std`, plus the selected k values |
| `robustness_raw_vs_cleaned.csv` | Raw and cleaned scores and the % drop |
| `precision_at_10.csv` | Retrieval check per representation and text version |
| `topic_pair_confusion.csv` | Share of post pairs from a close pair (IBM vs Mac hardware) and a far pair (forsale vs religion) that land in the same cluster |
| `runtime_memory.csv` | Embedding and clustering time and peak memory |
| `embed_log.json`, `cluster_log.json` | Raw timing / memory logs for every step |
| `k_selection_<rep>_<text>.json` | WCSS, silhouette (K-Means and Ward) and Ward merge gap for k = 5…40 |
| `selected_k.json` | k chosen by elbow, silhouette and merge gap |
| `cluster_summaries_<rep>_cleaned_k20.json` | Per cluster: size, c-TF-IDF keywords, extractive summary, central posts, true-topic mix |
| `dataset_stats.json` | Corpus size, posts per topic, average length raw vs cleaned |

## figures/

1. `1_metrics_k20_cleaned.png`: headline metric comparison
2. `2_robustness_raw_vs_cleaned.png`: raw vs cleaned NMI and F1
3. `3_k_selection.png`: elbow, silhouette and Ward merge-gap curves
4. `4_umap_clusters.png`: UMAP maps coloured by cluster, labelled with top keywords
5. `5_umap_true_topics.png`: the same maps coloured by true newsgroup
6. `6_cluster_topic_heatmap.png`: cluster × topic heatmap
7. `7_runtime.png`: embedding and clustering time

## dashboard/

`cluster_explorer.html` is a self-contained interactive explorer. Open it in any browser; it needs no server and no internet connection.

*Note: runtimes were measured on an Apple-silicon Mac (SBERT on the MPS GPU) and will differ on other machines.*
