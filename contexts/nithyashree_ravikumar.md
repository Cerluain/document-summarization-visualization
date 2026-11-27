# Nithyashree Ravikumar

- **Short Name (in schedule):** Nithya Shree
- **Course & Project:** CSE 573 Semantic Web Mining — *From Sparse to Contextual: Comparing TF-IDF and Transformer Embeddings for Document Clustering on 20 Newsgroups*
- **Owned Phases & Responsibilities:**
  - **Phase 01 — Kickoff & Data (Nov 9, all members):** Project kickoff and alignment on dataset & evaluation protocol.
  - **Phase 04 — Evaluation (Nov 24–30, with Chandana):** Evaluate all 16 setups consistently using held-aside true labels and unsupervised/retrieval metrics:
    - Cluster quality vs. 20 true topics: **Purity**, **NMI**, **ARI**, and **Pairwise Precision / Recall / F1**.
    - Unsupervised & retrieval checks: **Cosine Silhouette** and **Precision@10** (each post as a query; share of its 10 nearest neighbors from the same newsgroup).
    - **Robustness & Cost:** Measure score drop from raw to cleaned text (reliance on header/name/email clues) and compile runtime + memory tables.
    - Headline winner selection: Higher F1, NMI, and ARI at $k = 20$ on cleaned text (mean ± std over 5 seeds for K-Means), confirmed visually.
  - **Phase 05 — Wrap-up (Dec 1–9, all members):** UMAP/t-SNE visualizations with top keywords, stretch RAG demo (ASU Voyager), final demo (Dec 2), and final report (Dec 9).
- **Environment / Tooling Preferences:** *(Add personal Python/IDE/environment preferences here.)*
- **Notes for Agents:**
  - Always report K-Means metrics as `mean ± std` across the 5 random seeds and Ward metrics from its deterministic run.
  - Compare both closely related topics (`comp.sys.ibm.pc.hardware` vs. `comp.sys.mac.hardware`) and unrelated topics (`misc.forsale` vs. `soc.religion.christian`) when diagnosing errors.
