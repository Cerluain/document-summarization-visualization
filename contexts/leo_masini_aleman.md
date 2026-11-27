# Leo Masini Aleman

- **Short Name (in schedule):** Leo
- **Course & Project:** CSE 573 Semantic Web Mining — *From Sparse to Contextual: Comparing TF-IDF and Transformer Embeddings for Document Clustering on 20 Newsgroups*
- **Owned Phases & Responsibilities:**
  - **Phase 02 — Representations (Nov 10–16, with Shri Nithya):** Build both vector pipelines on the exact same 18,846 raw and cleaned posts:
    - *Classical:* TF-IDF (lowercase, stopword removal, lemmatization) + LSA (sparse → dense topic vectors).
    - *Transformer:* Sentence-BERT (`all-MiniLM-L6-v2`, 384-d, zero-shot without fine-tuning, text left unchanged).
  - **Phase 03 — Clustering (Nov 17–23, with Shri Nithya):** Run K-Means++ (5 fixed random seeds, reporting mean ± std) and Agglomerative Ward linkage (deterministic single run) across both representations and both text versions for selected $k$ (Elbow on WCSS for $k \in [5, 40]$, Ward dendrogram largest merge gap, Cosine Silhouette) and fixed $k = 20$ (16 total setups). Log runtime and memory for every run.
  - **Phase 05 — Wrap-up (Dec 1–9, all members):** UMAP/t-SNE visualizations with top keywords, stretch RAG demo (ASU Voyager), final demo (Dec 2), and final report (Dec 9).
- **Environment / Tooling Preferences:** *(Add personal Python/GPU/IDE preferences here.)*
- **Notes for Agents:**
  - Keep experimental design strictly "one factor at a time" — same 18,846 documents, same clustering algorithms, same $k$, and fixed seeds so differences are attributable to representation alone.
  - Record wall-clock runtime and memory consumption for both vectorization and clustering in every setup.
