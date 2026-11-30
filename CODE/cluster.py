"""Phase 03 - choose k and cluster every (representation x text version).

For each of the 4 embedding sets:
  1. k-selection over k = 5..40
       * Elbow    : K-Means WCSS curve, knee = point farthest from the end-to-end chord
       * Silhouette (cosine, fixed sample) for K-Means and Ward cuts
       * Ward dendrogram: largest jump in merge height
     selected k  -> K-Means: best silhouette; Ward: largest merge gap
  2. Final runs at k = 20 and at the selected k
       * K-Means++ x 5 seeds
       * Agglomerative Ward (deterministic, one linkage cut at any k)
  => 2 reps x 2 texts x 2 algorithms x 2 k choices = 16 setups.

Ward is run on L2-normalised vectors, so Euclidean distance is monotone in cosine.
"""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import config as C
from utils import load_json, save_json, track


def knee(ks, values):
    """Index of the point with max distance to the straight line between the ends."""
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    v = np.array(values)
    y = (v - v.min()) / (v.max() - v.min() + 1e-12)
    # line from (0, y0) to (1, y1)
    d = np.abs((y[-1] - y[0]) * x - (y - y[0]))
    return int(ks[int(np.argmax(d))])


def cosine_silhouette(X, labels, idx):
    if len(np.unique(labels[idx])) < 2:
        return float("nan")
    return float(silhouette_score(X[idx], labels[idx], metric="cosine"))


def ward_cut(Z, k):
    return fcluster(Z, t=k, criterion="maxclust") - 1


def main():
    rng = np.random.default_rng(C.RANDOM_STATE)
    log_path = C.RESULTS_DIR / "cluster_log.json"
    log = load_json(log_path)
    k_sel_all = {}

    for rep in C.REPRESENTATIONS:
        for text in C.TEXT_VERSIONS:
            name = f"{rep}_{text}"
            X = np.load(C.emb_path(rep, text))
            n = len(X)
            sample = rng.choice(n, size=min(C.SILHOUETTE_SAMPLE, n), replace=False)
            print(f"\n=== {name}  {X.shape}")

            # ---- Ward linkage (one tree, cut at any k) --------------------
            with track(log, f"{name}_ward_linkage"):
                Z = linkage(X.astype(np.float64), method="ward")
            heights = Z[:, 2]

            # ---- k-selection curves ---------------------------------------
            curves = {"k": C.K_RANGE, "wcss": [], "sil_kmeans": [], "sil_ward": [], "ward_gap": []}
            for k in C.K_RANGE:
                km = KMeans(k, init="k-means++", n_init=1, random_state=C.RANDOM_STATE).fit(X)
                curves["wcss"].append(float(km.inertia_))
                curves["sil_kmeans"].append(cosine_silhouette(X, km.labels_, sample))
                curves["sil_ward"].append(cosine_silhouette(X, ward_cut(Z, k), sample))
                # cutting into k clusters sits between merge n-k-1 and merge n-k
                curves["ward_gap"].append(float(heights[n - k] - heights[n - k - 1]))
            k_sel = {
                "elbow": knee(C.K_RANGE, curves["wcss"]),
                "silhouette_kmeans": int(C.K_RANGE[int(np.nanargmax(curves["sil_kmeans"]))]),
                "silhouette_ward": int(C.K_RANGE[int(np.nanargmax(curves["sil_ward"]))]),
                "ward_merge_gap": int(C.K_RANGE[int(np.argmax(curves["ward_gap"]))]),
            }
            k_sel["kmeans"] = k_sel["silhouette_kmeans"]
            k_sel["ward"] = k_sel["ward_merge_gap"]
            k_sel_all[name] = k_sel
            save_json(curves, C.RESULTS_DIR / f"k_selection_{name}.json")
            print(f"  k-selection: {k_sel}")

            # ---- final runs -----------------------------------------------
            out = {}
            for kind, k in (("k20", C.K_FIXED), ("ksel_kmeans", k_sel["kmeans"])):
                for seed in C.SEEDS:
                    with track(log, f"{name}_kmeans_{kind}_seed{seed}"):
                        km = KMeans(k, init="k-means++", n_init=C.KMEANS_N_INIT,
                                    random_state=seed).fit(X)
                    out[f"kmeans_{kind}_seed{seed}"] = km.labels_.astype(np.int16)
            for kind, k in (("k20", C.K_FIXED), ("ksel_ward", k_sel["ward"])):
                out[f"ward_{kind}"] = ward_cut(Z, k).astype(np.int16)
            np.savez_compressed(C.EMB_DIR / f"clusters_{name}.npz", **out)
            save_json(log, log_path)

    save_json(k_sel_all, C.RESULTS_DIR / "selected_k.json")


if __name__ == "__main__":
    main()
