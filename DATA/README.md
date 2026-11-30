# DATA

We use the public **20 Newsgroups** corpus (by-date version). We don't commit the
raw text or the embedding files because they are large and can be regenerated.
`CODE/preprocess.py` downloads the corpus automatically through scikit-learn and
caches it in `~/scikit_learn_data`.

```bash
cd CODE
python preprocess.py
```

## Dataset

| Property | Value |
|:--|:--|
| Source | [20 Newsgroups](http://qwone.com/~jason/20Newsgroups/), loaded with `sklearn.datasets.fetch_20newsgroups(subset="all")` |
| Posts | 18,846 (train 11,314 + test 7,532, merged) |
| Topics | 20 newsgroups, about 940 posts each (see `EVALUATIONS/results/dataset_stats.json`) |
| Labels | Kept in a separate file and used only by `evaluate.py` and to colour plots |

## Preprocessing steps

1. **Merge** the by-date train and test splits into one 18,846-post corpus.
2. Build two **aligned text versions**. Row *i* is the same post in both, so every comparison is paired:
   * **Raw**: posts exactly as distributed (headers, e-mail addresses, signatures and quoted replies kept).
   * **Cleaned**: headers, signature blocks and quoted replies removed (`remove=("headers", "footers", "quotes")`). Some posts become empty after cleaning. We keep them so the rows stay aligned.
3. **Representation-specific processing** (done in `embed.py`):
   * **TF-IDF + LSA**: lowercase, regex tokens of 2+ letters, scikit-learn English stop-word removal, WordNet lemmatization. Then TF-IDF (sublinear tf, `min_df=3`, `max_df=0.5`, up to 50k terms), TruncatedSVD to 100-d, and L2 normalisation.
   * **SBERT**: the text is left unchanged and encoded zero-shot with `all-MiniLM-L6-v2` (384-d, L2 normalised, first 256 word pieces).

## Files created locally (git-ignored)

```
DATA/processed/docs.jsonl          doc_id, raw, cleaned
DATA/processed/labels.csv          doc_id, label, topic   (evaluation only)
DATA/processed/topic_names.json
DATA/embeddings/{tfidf_lsa,sbert}_{raw,cleaned}.npy
DATA/embeddings/clusters_<rep>_<text>.npz   cluster labels of every run
DATA/embeddings/umap_<rep>_cleaned.npy      2-D UMAP coordinates
```
