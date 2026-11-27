# Shri Nithya Manjunatha

- **Short Name (in schedule):** Shri Nithya
- **Course & Project:** CSE 573 Semantic Web Mining — *From Sparse to Contextual: Comparing TF-IDF and Transformer Embeddings for Document Clustering on 20 Newsgroups*
- **Owned Phases & Responsibilities:**
  - **Phase 01 — Kickoff & Data (Nov 9, all members):** Project kickoff and alignment on data preprocessing & pipeline design.
  - **Phase 02 — Representations (Nov 10–16, with Leo):** Implement and benchmark TF-IDF + LSA (lowercase, stopword removal, lemmatization) and Sentence-BERT (`all-MiniLM-L6-v2`, 384-d, zero-shot) vector generation on raw and cleaned 20 Newsgroups posts.
  - **Phase 03 — Clustering (Nov 17–23, with Leo):** Run K-Means++ (5 seeds) and Agglomerative (Ward linkage) across all 16 factor combinations; perform $k$-selection via Elbow (WCSS $k \in [5, 40]$), dendrogram merge-gap cut, and Cosine Silhouette, plus fixed $k = 20$. Log runtime and memory per run.
  - **Phase 05 — Wrap-up (Dec 1–9, all members):** UMAP/t-SNE visualizations with top keywords, stretch RAG demo (ASU Voyager), final demo (Dec 2), and final report (Dec 9).
- **Environment / Tooling Preferences:** *(Add personal Python/GPU/IDE preferences here.)*
- **Notes for Agents:**
  - Leave text unchanged for SBERT (`all-MiniLM-L6-v2`), while applying lowercase, stopword removal, and lemmatization only to the TF-IDF + LSA branch.
  - Ensure cluster assignments, diagnostic curves (WCSS, silhouette, dendrogram merge gaps), and timing/memory logs are saved in a consistent format for Phase 04 evaluation.
