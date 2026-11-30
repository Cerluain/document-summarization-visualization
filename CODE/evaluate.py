"""Phase 04 - score all 16 setups against the held-aside true labels.

Label metrics      : Purity, NMI, ARI, Pairwise Precision / Recall / F1
Unsupervised       : Cosine Silhouette (fixed random sample)
Retrieval          : Precision@10 (each post is a query; share of its 10 nearest
                     cosine neighbours from the same newsgroup) - per representation
Robustness         : relative drop from RAW to CLEANED text
Cost               : runtime + memory from embed_log.json / cluster_log.json
Error analysis     : how often posts from a close / far topic pair share a cluster

K-Means is reported as mean +/- std over 5 seeds; Ward is one deterministic run.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.cluster import contingency_matrix

import config as C
from utils import load_json, save_json

METRICS = ["purity", "nmi", "ari", "pair_precision", "pair_recall", "pair_f1", "silhouette"]


def comb2(x):
    x = np.asarray(x, dtype=np.float64)
    return (x * (x - 1) / 2).sum()


def label_metrics(y, pred):
    cm = contingency_matrix(y, pred)          # rows = true topics, cols = clusters
    tp = comb2(cm)
    pred_pairs = comb2(cm.sum(axis=0))
    true_pairs = comb2(cm.sum(axis=1))
    p, r = tp / pred_pairs, tp / true_pairs
    return {
        "purity": cm.max(axis=0).sum() / cm.sum(),
        "nmi": normalized_mutual_info_score(y, pred),
        "ari": adjusted_rand_score(y, pred),
        "pair_precision": p,
        "pair_recall": r,
        "pair_f1": 2 * p * r / (p + r),
    }


def precision_at_k(X, y, k=10, chunk=2048):
    """Mean share of each post's k nearest neighbours (cosine, self excluded) with the same label."""
    hits = 0.0
    for s in range(0, len(X), chunk):
        sims = X[s:s + chunk] @ X.T
        rows = np.arange(sims.shape[0])
        sims[rows, rows + s] = -np.inf             # drop the query itself
        nn = np.argpartition(-sims, k, axis=1)[:, :k]
        hits += (y[nn] == y[s:s + chunk, None]).sum()
    return hits / (len(X) * k)


def pair_cooccurrence(y, pred, names, a, b):
    """Share of (topic a, topic b) post pairs that land in the same cluster."""
    ia, ib = names.index(a), names.index(b)
    ca = np.bincount(pred[y == ia], minlength=pred.max() + 1)
    cb = np.bincount(pred[y == ib], minlength=pred.max() + 1)
    return float((ca * cb).sum() / (ca.sum() * cb.sum()))


def main():
    labels = pd.read_csv(C.PROCESSED_DIR / "labels.csv")
    y = labels.label.to_numpy()
    names = load_json(C.PROCESSED_DIR / "topic_names.json")
    k_sel = load_json(C.RESULTS_DIR / "selected_k.json")
    rng = np.random.default_rng(C.RANDOM_STATE)
    sample = rng.choice(len(y), size=min(C.SILHOUETTE_SAMPLE, len(y)), replace=False)

    rows, p_at_10, pair_rows = [], [], []
    for rep in C.REPRESENTATIONS:
        for text in C.TEXT_VERSIONS:
            name = f"{rep}_{text}"
            X = np.load(C.emb_path(rep, text))
            runs = np.load(C.EMB_DIR / f"clusters_{name}.npz")
            print(f"Evaluating {name} ...")
            p_at_10.append({"representation": rep, "text": text,
                            "precision_at_10": precision_at_k(X, y, C.PRECISION_AT)})
            for key in runs.files:
                pred = runs[key].astype(int)
                alg = key.split("_")[0]
                k_choice = "k20" if "_k20" in key else "selected"
                seed = int(key.split("seed")[1]) if "seed" in key else None
                m = label_metrics(y, pred)
                m["silhouette"] = float(silhouette_score(X[sample], pred[sample], metric="cosine"))
                rows.append({"representation": rep, "text": text, "algorithm": alg,
                             "k_choice": k_choice, "k": int(len(np.unique(pred))),
                             "seed": seed, **m})
                if k_choice == "k20":
                    for tag, (a, b) in (("close", C.CLOSE_PAIR), ("far", C.FAR_PAIR)):
                        pair_rows.append({"representation": rep, "text": text, "algorithm": alg,
                                          "seed": seed, "pair": f"{a} vs {b}", "type": tag,
                                          "same_cluster_rate": pair_cooccurrence(y, pred, names, a, b)})

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(C.RESULTS_DIR / "all_runs.csv", index=False)

    # ---- 16-setup summary (mean +/- std over seeds) -----------------------
    keys = ["representation", "text", "algorithm", "k_choice"]
    agg = runs_df.groupby(keys).agg(k=("k", "first"), n_runs=("nmi", "size"),
                                    **{f"{m}_mean": (m, "mean") for m in METRICS},
                                    **{f"{m}_std": (m, "std") for m in METRICS}).reset_index()
    agg = agg.fillna({f"{m}_std": 0.0 for m in METRICS})
    p10 = pd.DataFrame(p_at_10)
    agg = agg.merge(p10, on=["representation", "text"])
    agg.round(4).to_csv(C.RESULTS_DIR / "summary_16_setups.csv", index=False)
    p10.round(4).to_csv(C.RESULTS_DIR / "precision_at_10.csv", index=False)

    # ---- robustness: raw -> cleaned drop ---------------------------------
    piv_keys = ["representation", "algorithm", "k_choice"]
    rob = []
    for (rep, alg, kc), g in agg.groupby(piv_keys):
        raw = g[g.text == "raw"].iloc[0]
        cln = g[g.text == "cleaned"].iloc[0]
        r = {"representation": rep, "algorithm": alg, "k_choice": kc}
        for m in ["nmi", "ari", "pair_f1", "purity"]:
            r[f"{m}_raw"] = raw[f"{m}_mean"]
            r[f"{m}_cleaned"] = cln[f"{m}_mean"]
            r[f"{m}_drop_pct"] = 100 * (raw[f"{m}_mean"] - cln[f"{m}_mean"]) / raw[f"{m}_mean"]
        r["p@10_drop_pct"] = 100 * (raw.precision_at_10 - cln.precision_at_10) / raw.precision_at_10
        rob.append(r)
    pd.DataFrame(rob).round(4).to_csv(C.RESULTS_DIR / "robustness_raw_vs_cleaned.csv", index=False)

    # ---- error analysis ---------------------------------------------------
    pairs = (pd.DataFrame(pair_rows)
             .groupby(["representation", "text", "algorithm", "pair", "type"])
             .same_cluster_rate.mean().reset_index().round(4))
    pairs.to_csv(C.RESULTS_DIR / "topic_pair_confusion.csv", index=False)

    # ---- runtime / memory -------------------------------------------------
    emb_log = load_json(C.RESULTS_DIR / "embed_log.json")
    cl_log = load_json(C.RESULTS_DIR / "cluster_log.json")
    cost = []
    for rep in C.REPRESENTATIONS:
        for text in C.TEXT_VERSIONS:
            name = f"{rep}_{text}"
            e = emb_log.get(name, {})
            km = [v["seconds"] for k, v in cl_log.items() if k.startswith(f"{name}_kmeans_k20")]
            w = cl_log.get(f"{name}_ward_linkage", {})
            cost.append({"representation": rep, "text": text,
                         "embed_seconds": e.get("seconds"), "embed_peak_rss_mb": e.get("peak_rss_mb"),
                         "kmeans_k20_seconds_mean": float(np.mean(km)) if km else None,
                         "ward_linkage_seconds": w.get("seconds"),
                         "ward_peak_rss_mb": w.get("peak_rss_mb"),
                         "dim": int(np.load(C.emb_path(rep, text), mmap_mode="r").shape[1])})
    cost_df = pd.DataFrame(cost)
    cost_df.to_csv(C.RESULTS_DIR / "runtime_memory.csv", index=False)

    # ---- headline: cleaned text, k = 20 ---------------------------------
    head = agg[(agg.text == "cleaned") & (agg.k_choice == "k20")]
    headline = {}
    for _, r in head.iterrows():
        headline[f"{r.representation}/{r.algorithm}"] = {
            m: f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_std']:.3f}" for m in ["nmi", "ari", "pair_f1", "purity", "silhouette"]
        } | {"precision_at_10": f"{r.precision_at_10:.3f}"}
    t = cost_df.set_index(["representation", "text"]).embed_seconds
    headline["embed_time_ratio_sbert_over_tfidf_cleaned"] = round(
        t[("sbert", "cleaned")] / t[("tfidf_lsa", "cleaned")], 1)
    headline["selected_k"] = k_sel
    save_json(headline, C.RESULTS_DIR / "headline.json")

    cols = ["representation", "text", "algorithm", "k_choice", "k", "nmi_mean", "ari_mean",
            "pair_f1_mean", "purity_mean", "silhouette_mean", "precision_at_10"]
    print(agg[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
