# Lakshmi Chandana Koyya

- **Short Name (in schedule):** Chandana
- **Course & Project:** CSE 573 Semantic Web Mining — *From Sparse to Contextual: Comparing TF-IDF and Transformer Embeddings for Document Clustering on 20 Newsgroups*
- **Owned Phases & Responsibilities:**
  - **Phase 01 — Kickoff & Data (Nov 9, lead with all members):** Presentation setup; load `20news-bydate` via `scikit-learn` (merge 60/40 train/test split into 18,846 posts across 20 topics); build both **raw** and **cleaned** text versions (strip headers, signatures, and quoted replies) while keeping true labels strictly aside.
  - **Phase 04 — Evaluation (Nov 24–30, with Nithya Shree):** Score all 16 experimental setups on Purity, NMI, ARI, Pairwise Precision/Recall/F1, Cosine Silhouette, and Precision@10; track raw-to-cleaned robustness drop, runtime, and memory usage.
  - **Phase 05 — Wrap-up (Dec 1–9, all members):** UMAP/t-SNE visualizations with top keywords, stretch RAG demo (ASU Voyager), final demo (Dec 2), and final report (Dec 9).
- **Environment / Tooling Preferences:** *(Add personal Python/IDE/environment preferences here.)*
- **Notes for Agents:**
  - Ensure true labels are never leaked into preprocessing, representation, or clustering steps; labels are only touched in Phase 04 evaluation.
  - Keep raw vs. cleaned document alignment (`18,846` posts) identical across all downstream pipelines so paired comparisons remain valid.
