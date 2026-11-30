"""Phase 01 - load 20 Newsgroups and build aligned RAW and CLEANED text versions.

* Train + test splits of 20news-bydate are merged -> 18,846 posts, 20 topics.
* RAW     : posts exactly as distributed (headers, signatures, quoted replies kept).
* CLEANED : headers, signature blocks and quoted replies removed
            (scikit-learn's remove=('headers', 'footers', 'quotes')).
* Row i is the same post in both versions, so every comparison is paired.
* True labels are written to a separate file and are only read in evaluate.py.
"""
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups

import config as C
from utils import save_json


def load(remove=()):
    d = fetch_20newsgroups(subset="all", remove=remove, shuffle=False)
    return d.data, d.target, d.target_names


def main():
    print("Loading 20 Newsgroups (train + test) ...")
    raw, y_raw, names = load()
    cleaned, y_clean, _ = load(remove=("headers", "footers", "quotes"))
    assert np.array_equal(y_raw, y_clean), "raw / cleaned rows are not aligned"

    cleaned = [t.strip() for t in cleaned]
    df = pd.DataFrame({"doc_id": np.arange(len(raw)), "raw": raw, "cleaned": cleaned})
    df.to_json(C.PROCESSED_DIR / "docs.jsonl", orient="records", lines=True)

    # labels kept aside - only used for evaluation
    pd.DataFrame({"doc_id": df.doc_id, "label": y_raw,
                  "topic": [names[i] for i in y_raw]}
                 ).to_csv(C.PROCESSED_DIR / "labels.csv", index=False)
    save_json(names, C.PROCESSED_DIR / "topic_names.json")

    def words(s):
        return s.str.split().str.len()

    stats = {
        "n_docs": int(len(df)),
        "n_topics": len(names),
        "docs_per_topic": pd.Series(y_raw).map(dict(enumerate(names))).value_counts().sort_index().to_dict(),
        "raw_mean_words": round(float(words(df.raw).mean()), 1),
        "cleaned_mean_words": round(float(words(df.cleaned).mean()), 1),
        "cleaned_empty_docs": int((df.cleaned.str.len() == 0).sum()),
    }
    save_json(stats, C.RESULTS_DIR / "dataset_stats.json")
    print(f"Saved {stats['n_docs']} docs | raw {stats['raw_mean_words']} words/doc, "
          f"cleaned {stats['cleaned_mean_words']} words/doc, "
          f"{stats['cleaned_empty_docs']} empty after cleaning")


if __name__ == "__main__":
    main()
