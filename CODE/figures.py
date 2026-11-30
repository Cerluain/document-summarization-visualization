"""Phase 05 - static figures for the slides / report (EVALUATIONS/figures).

  1_metrics_k20_cleaned.png      headline metric comparison
  2_robustness_raw_vs_cleaned.png raw vs cleaned NMI / F1
  3_k_selection.png              elbow, silhouette and Ward merge-gap curves
  4_umap_clusters.png            UMAP maps coloured by cluster, labelled with keywords
  5_umap_true_topics.png         same maps coloured by true newsgroup
  6_cluster_topic_heatmap.png    cluster x topic heatmap (row normalised)
  7_runtime.png                  embedding + clustering cost
UMAP coordinates are cached in DATA/embeddings for the dashboard.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

import config as C  # noqa: E402
from utils import load_json  # noqa: E402

REP_LABEL = {"tfidf_lsa": "TF-IDF + LSA", "sbert": "SBERT"}
ALG_LABEL = {"kmeans": "K-Means", "ward": "Ward"}
PALETTE = {"TF-IDF + LSA": "#8c8c8c", "SBERT": "#2a6fdb"}
sns.set_theme(style="whitegrid", context="talk", font_scale=0.8)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  saved", name)


def umap_coords(rep):
    path = C.EMB_DIR / f"umap_{rep}_cleaned.npy"
    if path.exists():
        return np.load(path)
    import umap
    X = np.load(C.emb_path(rep, "cleaned"))
    U = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine",
                  random_state=C.RANDOM_STATE).fit_transform(X).astype(np.float32)
    np.save(path, U)
    return U


def main():
    summ = pd.read_csv(C.RESULTS_DIR / "summary_16_setups.csv")
    summ["Representation"] = summ.representation.map(REP_LABEL)
    summ["Algorithm"] = summ.algorithm.map(ALG_LABEL)
    labels = pd.read_csv(C.PROCESSED_DIR / "labels.csv")
    names = load_json(C.PROCESSED_DIR / "topic_names.json")

    # 1 ── headline metrics
    h = summ[(summ.text == "cleaned") & (summ.k_choice == "k20")]
    metrics = [("nmi", "NMI"), ("ari", "ARI"), ("pair_f1", "Pairwise F1"), ("purity", "Purity")]
    fig, axes = plt.subplots(1, len(metrics) + 1, figsize=(17, 4.2), sharey=True)
    for ax, (m, title) in zip(axes, metrics):
        sns.barplot(data=h, x="Algorithm", y=f"{m}_mean", hue="Representation", palette=PALETTE, ax=ax)
        # error bars for K-Means seeds
        for bar_group, rep in zip(ax.containers, h.Representation.unique()):
            sub = h[h.Representation == rep].set_index("Algorithm").reindex(["K-Means", "Ward"])
            ax.errorbar([b.get_x() + b.get_width() / 2 for b in bar_group], sub[f"{m}_mean"],
                        yerr=sub[f"{m}_std"], fmt="none", c="k", capsize=3)
            ax.bar_label(bar_group, fmt="%.2f", fontsize=9)
        ax.set(title=title, xlabel="", ylabel="score" if ax is axes[0] else "")
        ax.legend_.remove()
    p10 = summ.drop_duplicates(["representation", "text"])
    p10 = p10[p10.text == "cleaned"]
    sns.barplot(data=p10, x="Representation", y="precision_at_10", hue="Representation",
                palette=PALETTE, ax=axes[-1], legend=False)
    for cont in axes[-1].containers:
        axes[-1].bar_label(cont, fmt="%.2f", fontsize=9)
    axes[-1].set(title="Precision@10", xlabel="")
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("Cleaned text, k = 20 (K-Means: mean ± std over 5 seeds)", y=1.14)
    save(fig, "1_metrics_k20_cleaned.png")

    # 2 ── robustness
    r = summ[summ.k_choice == "k20"].copy()
    r["setup"] = r.Representation + "\n" + r.Algorithm
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, (m, title) in zip(axes, [("nmi", "NMI"), ("pair_f1", "Pairwise F1")]):
        sns.barplot(data=r, x="setup", y=f"{m}_mean", hue="text", hue_order=["raw", "cleaned"],
                    palette=["#f2a541", "#3a7d44"], ax=ax)
        for cont in ax.containers:
            ax.bar_label(cont, fmt="%.2f", fontsize=9)
        ax.set(title=f"{title}: raw vs cleaned (k = 20)", xlabel="", ylabel=title)
    save(fig, "2_robustness_raw_vs_cleaned.png")

    # 3 ── k-selection curves
    sel = load_json(C.RESULTS_DIR / "selected_k.json")
    fig, axes = plt.subplots(3, 4, figsize=(18, 10), sharex=True)
    for j, (rep, text) in enumerate([(r_, t) for r_ in C.REPRESENTATIONS for t in C.TEXT_VERSIONS]):
        cv = load_json(C.RESULTS_DIR / f"k_selection_{rep}_{text}.json")
        s = sel[f"{rep}_{text}"]
        axes[0, j].plot(cv["k"], cv["wcss"], "o-", ms=3)
        axes[0, j].axvline(s["elbow"], ls="--", c="r")
        axes[0, j].set_title(f"{REP_LABEL[rep]} / {text}\nElbow (WCSS) → k={s['elbow']}")
        axes[1, j].plot(cv["k"], cv["sil_kmeans"], "o-", ms=3, label="K-Means")
        axes[1, j].plot(cv["k"], cv["sil_ward"], "s-", ms=3, label="Ward")
        axes[1, j].axvline(s["silhouette_kmeans"], ls="--", c="C0")
        axes[1, j].set_title(f"Cosine silhouette → k={s['silhouette_kmeans']} (KM)")
        axes[1, j].legend(fontsize=8)
        axes[2, j].bar(cv["k"], cv["ward_gap"], color="C2")
        axes[2, j].set_title(f"Ward merge gap → k={s['ward_merge_gap']}")
        axes[2, j].set_xlabel("k")
    for ax in axes.flat:
        ax.axvline(C.K_FIXED, ls=":", c="grey")
    save(fig, "3_k_selection.png")

    # 4/5 ── UMAP maps
    topic_ids = labels.label.to_numpy()
    fig_c, axc = plt.subplots(1, 2, figsize=(18, 8.5))
    fig_t, axt = plt.subplots(1, 2, figsize=(18, 8.5))
    cmap = plt.get_cmap("tab20")
    for i, rep in enumerate(C.REPRESENTATIONS):
        print(f"  UMAP {rep} ...")
        U = umap_coords(rep)
        pred = np.load(C.EMB_DIR / f"clusters_{rep}_cleaned.npz")["kmeans_k20_seed0"].astype(int)
        summaries = load_json(C.RESULTS_DIR / f"cluster_summaries_{rep}_cleaned_k20.json")
        axc[i].scatter(U[:, 0], U[:, 1], c=pred, cmap="tab20", s=1.5, alpha=0.5, rasterized=True)
        for cl in summaries:
            pts = U[pred == cl["cluster"]]
            cx, cy = np.median(pts, axis=0)
            axc[i].text(cx, cy, "\n".join(cl["keywords"][:3]), fontsize=7.5, ha="center",
                        va="center", bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.75, lw=0))
        axc[i].set_title(f"{REP_LABEL[rep]} — K-Means k=20 clusters (cleaned)")
        axt[i].scatter(U[:, 0], U[:, 1], c=topic_ids, cmap="tab20", s=1.5, alpha=0.5, rasterized=True)
        axt[i].set_title(f"{REP_LABEL[rep]} — coloured by true newsgroup")
        for ax in (axc[i], axt[i]):
            ax.set_xticks([]); ax.set_yticks([])
    handles = [plt.Line2D([], [], marker="o", ls="", color=cmap(t), label=n) for t, n in enumerate(names)]
    fig_t.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.12))
    save(fig_c, "4_umap_clusters.png")
    save(fig_t, "5_umap_true_topics.png")

    # 6 ── cluster x topic heatmap
    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    for ax, rep in zip(axes, C.REPRESENTATIONS):
        pred = np.load(C.EMB_DIR / f"clusters_{rep}_cleaned.npz")["kmeans_k20_seed0"].astype(int)
        ct = pd.crosstab(pred, labels.topic).reindex(columns=names, fill_value=0)
        ct = ct.div(ct.sum(axis=1), axis=0)
        ct = ct.iloc[np.argsort(ct.to_numpy().argmax(axis=1))]   # order rows by majority topic
        summaries = {c["cluster"]: c for c in load_json(C.RESULTS_DIR / f"cluster_summaries_{rep}_cleaned_k20.json")}
        ylabels = [f"{c}: {', '.join(summaries[c]['keywords'][:3])}" for c in ct.index]
        sns.heatmap(ct, cmap="Blues", vmin=0, vmax=1, ax=ax, cbar=ax is axes[-1],
                    yticklabels=ylabels, xticklabels=names)
        ax.set(title=f"{REP_LABEL[rep]}: share of each cluster by true topic", xlabel="", ylabel="")
        ax.tick_params(axis="x", labelrotation=90, labelsize=9)
        ax.tick_params(axis="y", labelsize=9)
    save(fig, "6_cluster_topic_heatmap.png")

    # 7 ── runtime
    cost = pd.read_csv(C.RESULTS_DIR / "runtime_memory.csv")
    cost["Representation"] = cost.representation.map(REP_LABEL)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.barplot(data=cost, x="text", y="embed_seconds", hue="Representation", palette=PALETTE, ax=axes[0])
    axes[0].set(title="Embedding time (s)", xlabel="", ylabel="seconds")
    sns.barplot(data=cost, x="text", y="kmeans_k20_seconds_mean", hue="Representation", palette=PALETTE, ax=axes[1])
    axes[1].set(title="K-Means fit time, k=20 (s / seed)", xlabel="", ylabel="seconds")
    for ax in axes:
        for cont in ax.containers:
            ax.bar_label(cont, fmt="%.1f", fontsize=9)
    save(fig, "7_runtime.png")


if __name__ == "__main__":
    main()
