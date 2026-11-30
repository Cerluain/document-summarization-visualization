"""Cluster summarization: c-TF-IDF keywords + extractive summaries.

For the headline setups (cleaned text, k = 20, K-Means seed 0) of both
representations:
  * c-TF-IDF  : all posts of a cluster are treated as one document;
                tf(t, c) = # posts in c containing t;  weight = tf_norm(t, c) * log(1 + A / f(t)),
                A = average words per cluster, f(t) = frequency of t over all clusters.
  * Summary   : take the posts nearest the cluster centroid and pick the
                sentences with the highest mean c-TF-IDF weight.
  * Topic mix : top true newsgroups in the cluster (evaluation only - labels are
                not used to build the keywords or summaries).
"""
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

import config as C
from embed import make_analyzer
from utils import save_json

N_KEYWORDS = 10
N_CENTRAL_DOCS = 15
N_SENTENCES = 3
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")
# conversational filler left after stop-word removal (e.g. "don" from "don't");
# only removed for keyword display, not from the TF-IDF representation
FILLER = {"don", "just", "like", "know", "think", "doe", "say", "said", "use", "used",
          "want", "way", "make", "good", "time", "thing", "really", "going", "ve", "ll",
          "didn", "isn", "doesn", "edu", "com", "wa", "ha", "people", "right", "new"}


def c_tfidf(texts, labels, analyzer):
    """Each word counts at most once per post (binary), so one uuencoded post that
    repeats 'ax' thousands of times cannot dominate its cluster's keywords."""
    k = labels.max() + 1
    cv = CountVectorizer(analyzer=lambda d: [w for w in analyzer(d) if w not in FILLER],
                         binary=True, min_df=5)
    B = cv.fit_transform(texts)                                    # posts x terms (0/1)
    onehot = sp.csr_matrix((np.ones(len(labels)), (labels, np.arange(len(labels)))),
                           shape=(k, len(labels)))
    tf = (onehot @ B).toarray().astype(np.float64)                 # clusters x terms
    tf_norm = tf / np.maximum(tf.sum(axis=1, keepdims=True), 1)
    avg_words = tf.sum() / k
    idf = np.log(1 + avg_words / np.maximum(tf.sum(axis=0), 1))
    return tf_norm * idf, np.array(cv.get_feature_names_out())


def extractive_summary(texts, analyzer, weights, vocab_index):
    cands = []
    for t in texts:
        for s in SENT_SPLIT.split(t):
            s = " ".join(s.split())
            n_words = len(s.split())
            if not 6 <= n_words <= 45 or "@" in s or "http" in s:
                continue
            toks = [vocab_index[w] for w in analyzer(s) if w in vocab_index]
            if len(toks) < 3:
                continue
            cands.append((weights[toks].sum() / np.sqrt(len(toks) + 5), s))
    seen, out = set(), []
    for _, s in sorted(cands, key=lambda c: -c[0]):
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
        if len(out) == N_SENTENCES:
            break
    return out


def main():
    docs = pd.read_json(C.PROCESSED_DIR / "docs.jsonl", lines=True)
    texts = docs["cleaned"].fillna("").to_numpy()
    labels = pd.read_csv(C.PROCESSED_DIR / "labels.csv")
    analyzer = make_analyzer()

    for rep in C.REPRESENTATIONS:
        X = np.load(C.emb_path(rep, "cleaned"))
        pred = np.load(C.EMB_DIR / f"clusters_{rep}_cleaned.npz")["kmeans_k20_seed0"].astype(int)
        W, vocab = c_tfidf(texts, pred, analyzer)
        vocab_index = {w: i for i, w in enumerate(vocab)}
        clusters = []
        for c in range(pred.max() + 1):
            members = np.where(pred == c)[0]
            centroid = X[members].mean(axis=0)
            central = members[np.argsort(-(X[members] @ centroid))[:N_CENTRAL_DOCS]]
            topic_counts = labels.topic.iloc[members].value_counts()
            empty_share = float(np.mean([len(t) < 20 for t in texts[members]]))
            keywords = vocab[np.argsort(-W[c])[:N_KEYWORDS]].tolist()
            if empty_share > 0.5:          # cluster of posts left (almost) empty by cleaning
                keywords = ["(empty after cleaning)"]
            clusters.append({
                "cluster": c,
                "size": int(len(members)),
                "empty_post_share": round(empty_share, 3),
                "keywords": keywords,
                "summary": extractive_summary(texts[central], analyzer, W[c], vocab_index),
                "central_doc_ids": central[:5].tolist(),
                "top_topics": [{"topic": t, "share": round(n / len(members), 3)}
                               for t, n in topic_counts.head(3).items()],
            })
        save_json(clusters, C.RESULTS_DIR / f"cluster_summaries_{rep}_cleaned_k20.json")
        print(f"\n{rep}: keywords of the 5 largest clusters")
        for cl in sorted(clusters, key=lambda c: -c["size"])[:5]:
            print(f"  #{cl['cluster']:>2} ({cl['size']:>4}) {', '.join(cl['keywords'][:6])}"
                  f"  -> {cl['top_topics'][0]['topic']}")


if __name__ == "__main__":
    main()
