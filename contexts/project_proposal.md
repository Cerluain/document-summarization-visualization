# From Sparse to Contextual: Comparing TF-IDF and Transformer Embeddings for Document Clustering on 20 Newsgroups

**Authors:**
- Lakshmi Chandana Koyya (`lkoyya@asu.edu`)
- Leo Masini Aleman (`lmasinia@asu.edu`)
- Shri Nithya Manjunatha (`smanju28@asu.edu`)
- Nithya Shree Ravi Kumar (`nraviku6@asu.edu`)

---

## Abstract

Document clustering is a valuable process that groups unlabeled documents, making data organization at scale possible. Yet the quality of the clusters depends heavily on how rich the vector embeddings are that are fed to the clustering algorithm. Common approaches such as Term Frequency–Inverse Document Frequency (TF-IDF) and Latent Semantic Analysis (LSA) are traditionally utilized for forming these vector embeddings. The modern alternative of using Sentence-BERT (SBERT), which utilizes self-attention, creates semantically rich vector embeddings. This paper evaluates the difference in the quality of clusters created by the classical TF-IDF + LSA and modern SBERT pipelines, using the 20 Newsgroups dataset. The clustering and visualization algorithms are standardized across both pipelines, using K-Means and Agglomerative Clustering for grouping, and UMAP for visualization. The clustering quality is evaluated using Purity, pairwise F1-score, NMI, ARI, and Silhouette Score, as well as the Precision@10 metric to evaluate downstream retrieval performance. In addition, a raw and cleaned version of the dataset is used to evaluate the reliance of each method on surface-level metadata.

## Index Terms

Document Clustering, Sentence-BERT, TF-IDF, Latent Semantic Analysis, Unsupervised Learning, 20 Newsgroups, Dimensionality Reduction.

---

## I. Problem Definition

Every day, a large amount of text is posted online in forums, news sites, and social media. Most of this text does not come with labels, so it is difficult to organize or search. Document clustering solves this problem by automatically grouping similar documents together without using any labels. This helps people find related content, discover common topics, and understand large text collections quickly [1].

The quality of clustering depends heavily on how each document is converted into numbers, which is called the *document representation*. Older methods, such as Term Frequency–Inverse Document Frequency (TF-IDF), represent a document by counting its words. These methods are simple and fast, but they do not understand meaning. For example, they treat "car" and "automobile" as completely different words. Newer transformer-based models, such as Sentence-BERT [2], represent documents as dense vectors that capture meaning and context. Recent studies have shown that these transformer-based representations can produce better clusters than word-count methods [3], [4], and embedding models are now widely evaluated on clustering tasks, including the 20 Newsgroups dataset [5]. However, these models are larger and slower, and it is not always clear how much better they are in practice, especially when surface clues such as e-mail headers are removed from the text.

The goal of this project is to compare a classical representation and a modern transformer-based representation for document clustering on the 20 Newsgroups dataset. To keep the comparison fair, both representations will be clustered using the same algorithms and evaluated using the same metrics. The true topic labels will not be used during clustering. They will be used only at the end to measure how well the clusters match the real topics.

### A. Classical Baseline Models

The classical pipeline will represent documents using word statistics.

- **TF-IDF:** Each document will be represented as a vector of weighted word counts. Words that appear often in a document but rarely in the whole dataset will receive higher weights.
- **Latent Semantic Analysis (LSA):** The TF-IDF matrix is very large and sparse, which makes clustering difficult. LSA [6] will reduce it to a small number of topic-like dimensions, so that documents with related words are placed closer together.

### B. Transformer-Based Models

The modern pipeline will represent documents using pre-trained transformer models.

- **Sentence Embeddings:** Models such as Sentence-BERT [2] will convert each document into a dense vector that captures its meaning and context.
- **No Additional Training:** The models will be used as they are, without any fine-tuning. This keeps the comparison fair, since the classical pipeline also does not use the topic labels.

### C. Comparison Dimensions

Both pipelines will be compared in the following ways:

- **Clustering Algorithms:** K-Means and Agglomerative Clustering will be applied to both representations, so that any difference in results comes from the representation itself.
- **Number of Clusters:** The Elbow method will be used with K-Means, and a dendrogram will be used with Agglomerative Clustering, to find the best number of clusters for each representation.
- **Cluster Quality:** Clusters will be compared with the true topics using Purity, Precision, Recall, F1-score, Normalized Mutual Information (NMI), and Adjusted Rand Index (ARI), and their internal quality will be measured using the Silhouette Score.
- **Robustness:** Results on raw text will be compared with results on cleaned text, where headers, signatures, and quoted replies are removed.
- **Efficiency:** The time and memory needed to create the representations and run clustering will be recorded.
- **Retrieval Quality:** Both representations will also be compared on a search task using Precision@10, and the better one will be used in an optional Retrieval-Augmented Generation (RAG) demonstration.

---

## II. Data Sets

This project uses the 20 Newsgroups dataset, a standard benchmark for document clustering and text classification research. It contains about 20,000 posts collected from 20 different online discussion forums, with documents split roughly evenly across all 20 categories.

Some categories are closely related in topic, such as `comp.sys.ibm.pc.hardware` and `comp.sys.mac.hardware`, which both discuss computer hardware and differ mainly by platform. Others are unrelated, such as `misc.forsale` and `soc.religion.christian`. This mix of closely related and unrelated categories makes the dataset a useful test for whether a clustering method can separate both subtle and obvious topic differences.

Three versions of the dataset are available:

- **20news-19997:** the original dataset (~19,997 documents). Includes duplicate cross-posted messages and full message headers.
- **20news-bydate:** a cleaned version (~18,846 documents) with duplicates removed, newsgroup-identifying headers stripped, and a fixed 60/40 train/test split by date.
- **20news-18828:** a cleaned version (~18,828 documents) with duplicates removed and only sender and subject headers kept, but no predefined train/test split.

We use the **20news-bydate** version. Removing duplicate cross-posts prevents identical documents from trivially clustering together, which would inflate performance without reflecting a real improvement in the method. Removing headers that name the newsgroup prevents a model from identifying the topic directly from metadata rather than from the content of the post. The fixed train/test split also makes our results easier to reproduce and compare against other work using the same dataset.

Preprocessing differs between the two representations being compared. In the cleaned version of the text, headers, signatures, and quoted replies are removed for both representations. For TF-IDF, we also lowercase the text, remove punctuation, numbers, and stopwords, and apply lemmatization. For Sentence-BERT, no further changes are made, since transformer-based models use case and punctuation as part of how they encode meaning.

---

## III. State-of-Art Methods & Algorithms

### A. Classical Document Representation

TF-IDF represents each document as a vector of word weights [7]. A word gets a high weight if it appears often in one document but rarely in the rest of the collection. TF-IDF is simple and fast, but its vectors are very large and mostly zeros, and it treats words with the same meaning, such as "car" and "automobile", as unrelated. Latent Semantic Analysis (LSA) [6] reduces the TF-IDF matrix to a few hundred dimensions, so that words which often appear together are grouped and related documents move closer. Topic models such as LDA [8] are another classical option, but LSA is used here because it produces a vector space that can be clustered in the same way as transformer embeddings.

### B. Transformer-Based Embeddings

Transformer models such as BERT [9] understand words based on their context, but they are not designed to produce one good vector for a whole document. Sentence-BERT (SBERT) [2] fine-tunes BERT-style models so that texts with similar meaning get similar vectors. Ready-made models such as `all-MiniLM-L6-v2` can be used directly without extra training. Benchmarks such as MTEB [5], which includes 20 Newsgroups, and earlier studies [3], [4] show that these embeddings usually cluster better than TF-IDF, but at a higher computing cost. One limit is that they read only a fixed number of words, so very long posts are cut off.

### C. Clustering Algorithms

**K-Means** [10] splits documents into $k$ groups by assigning each document to its nearest cluster centre and updating the centres until they stop changing. The k-means++ method [11] is used to pick good starting centres. **Agglomerative Clustering** starts with every document as its own cluster and repeatedly merges the two closest clusters. Ward linkage [12] merges the pair that keeps clusters most compact, and the merge history can be drawn as a tree called a dendrogram.

To choose the number of clusters, the Elbow method is used for K-Means and the dendrogram is used for Agglomerative Clustering. Since the Elbow curve is often unclear on text data, the silhouette score is also checked for different values of $k$. Methods such as HDBSCAN and BERTopic [1] can find the number of clusters automatically, but they are not used in the main comparison so that both representations are clustered in exactly the same way.

### D. Evaluation Metrics

**Purity** [13] checks whether each cluster mostly contains one true category. It does not notice when one category is split across several clusters, so two more label-based metrics are used. **Normalized Mutual Information (NMI)** [14] rewards clusters that are both pure and complete, and the **Adjusted Rand Index (ARI)** [15] checks whether pairs of documents are correctly kept together or apart, while correcting for chance. All three range up to 1, where higher is better. The **Silhouette Score** [16] needs no labels and measures how tight and well separated the clusters are, from −1 to 1. Since it is calculated inside each representation's own vector space, it is used to tune each pipeline, while purity, NMI, and ARI are used to compare the two representations.

### E. Semantic Retrieval and RAG

The same document vectors can also be used for search, by returning the documents most similar to a query. Search quality can be measured with Precision@$k$ [13], the share of the top $k$ results that are relevant. Retrieval-Augmented Generation (RAG) [17] adds a large language model (LLM) on top of search. The LLM first receives the most relevant documents and then answers a question using only them, which reduces made-up answers. Since RAG depends on good retrieval, its quality also depends on the document representation.

---

## IV. Research Plan

### A. Phase 1: Data Gathering

The 20news-bydate dataset will be loaded using scikit-learn. The training and test parts will be combined into one set of about 18,846 documents, since no model is trained on the labels. The labels will be kept aside and used only for evaluation, and all settings will be chosen without looking at them.

### B. Phase 2: Data Cleaning and Preprocessing

Two versions of the text will be prepared: a *raw* version and a *cleaned* version with headers, signatures, and quoted replies removed. Comparing them will show whether a method relies on surface clues such as names and e-mail addresses. For TF-IDF, the text will be lowercased and stopwords, punctuation, and numbers removed before lemmatization. For SBERT, no further changes will be made, since the model uses case and punctuation to understand meaning.

### C. Phase 3: Representation and Clustering

The classical pipeline will build TF-IDF vectors and reduce them with LSA. The transformer pipeline will encode each document with a pre-trained SBERT model. Both will be clustered with K-Means and Agglomerative Clustering, with $k$ chosen using the Elbow method, dendrogram, and silhouette score. Every setup will also be run with $k = 20$, the true number of categories, for a fair comparison. Fixed random seeds will be used, and running time and memory will be recorded. Table I summarises the setups.

**TABLE I — Experimental Setups**

| Factor | Options |
|:--|:--|
| Text version | Raw, Cleaned |
| Representation | TF-IDF + LSA, SBERT |
| Algorithm | K-Means, Agglomerative (Ward) |
| Number of clusters | Selected $k$, fixed $k = 20$ |
| Clustering metrics | Purity, Precision, Recall, F1, NMI, ARI, Silhouette |
| Retrieval metric | Precision@10 |

### D. Phase 4: Evaluation and Visualization

All setups will be scored with the metrics in Table I, and K-Means results will be averaged over several random seeds. For retrieval, each document will be used as a query, and Precision@10 will count how many of its ten closest documents share its newsgroup. The clusters will be shown in 2D using UMAP [18] or t-SNE [19], coloured by cluster and by true category side by side. Each cluster will also be labelled with its top keywords.

---

## V. Evaluation Plan

All setups in Table I will be evaluated in the same way, so that the two representations can be compared fairly.

**Number of Clusters:** For K-Means, the Elbow method will plot the within-cluster sum of squares for $k = 5$ to $40$. For Agglomerative Clustering, the dendrogram will be cut where the gap between merges is largest. The Silhouette Score will also be checked for each $k$. Every setup will also be run with $k = 20$, the true number of categories.

**Comparison with True Topics:** The topic labels will be used only at this stage. Along with Purity, NMI, and ARI, we will compute pairwise Precision, Recall, and F1-score [13]. A pair of documents is a true positive (TP) if both are in the same cluster and the same category, a false positive (FP) if they share a cluster but not a category, and a false negative (FN) if they share a category but not a cluster:

$$
P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2PR}{P + R} \tag{1}
$$

Low precision means clusters mix topics, and low recall means a topic is split across clusters.

**Other Measures:** The Silhouette Score will be used to tune each pipeline, Precision@10 will measure retrieval quality, and the drop in scores from raw to cleaned text will show how much each method relies on surface clues. Running time and memory will also be compared.

**Deciding the Better Representation:** Each K-Means setup will be run with five random seeds, and the mean and standard deviation will be reported. The main comparison will use $k = 20$ on the cleaned text, and the representation with higher F1-score, NMI, and ARI will be considered better. The UMAP and t-SNE plots and the top keywords of each cluster will be used to check that the clusters are meaningful to a human reader.

---

## VI. Project Timeline: Tasks, Descriptions, Deadlines

**TABLE II — Tasks and Deadlines**

| Task | Date |
|:--|:--|
| Project Kickoff and Proposal Development | August 26th – October 7th |
| Data Collection and Preprocessing | October 14th |
| TF-IDF + LSA Representation | October 21st |
| SBERT Embeddings | October 21st |
| K-Means Clustering/Analysis | October 28th |
| Agglomerative Clustering/Analysis | October 28th |
| Elbow, Dendrogram, and Silhouette Analysis | November 4th |
| Evaluation (Purity, Precision, Recall, F1, NMI, ARI) | November 10th |
| Retrieval Evaluation (Precision@10) | November 10th |
| Visualization Checkpoint and Review (UMAP, t-SNE) | November 14th |
| RAG Demo (Stretch Goal) | November 21st |
| Final Deliverable | November 28th |

| Deliverable | Date |
|:--|:--|
| Project Proposal | October 7th |
| Project Presentation | November 18th |
| Project Demo Submission | December 2nd |
| Final Project Report | December 9th |

---

## VII. Division of Work

**TABLE III — Division of Work**

| Task | Assignee |
|:--|:--|
| Data collection and preprocessing (raw and cleaned text); retrieval evaluation (Precision@10) | Chandana |
| TF-IDF + LSA representation; K-Means clustering and Elbow analysis; RAG demo (stretch goal) | Leo |
| SBERT embeddings; Agglomerative clustering and dendrogram analysis | Shri Nithya |
| Clustering evaluation (Purity, Precision, Recall, F1, NMI, ARI, Silhouette); UMAP and t-SNE visualization | Nithya Shree |
| Report writing | All members |

---

## References

[1] M. Grootendorst, "BERTopic: Neural topic modeling with a class-based TF-IDF procedure," *arXiv preprint arXiv:2203.05794*, 2022.

[2] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proc. Conf. Empirical Methods in Natural Language Processing and Int. Joint Conf. Natural Language Processing (EMNLP-IJCNLP)*, 2019, pp. 3982–3992.

[3] A. Subakti, H. Murfi, and N. Hariadi, "The performance of BERT as data representation of text clustering," *Journal of Big Data*, vol. 9, no. 1, p. 15, 2022.

[4] A. Petukhova, J. P. Matos-Carvalho, and N. Fachada, "Text clustering with large language model embeddings," *International Journal of Cognitive Computing in Engineering*, vol. 6, pp. 100–108, 2025.

[5] N. Muennighoff, N. Tazi, L. Magne, and N. Reimers, "MTEB: Massive text embedding benchmark," in *Proc. 17th Conf. European Chapter of the Association for Computational Linguistics (EACL)*, Dubrovnik, Croatia, 2023, pp. 2014–2037.

[6] S. Deerwester, S. T. Dumais, G. W. Furnas, T. K. Landauer, and R. Harshman, "Indexing by latent semantic analysis," *Journal of the American Society for Information Science*, vol. 41, no. 6, pp. 391–407, 1990.

[7] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information Processing & Management*, vol. 24, no. 5, pp. 513–523, 1988.

[8] D. M. Blei, A. Y. Ng, and M. I. Jordan, "Latent Dirichlet allocation," *Journal of Machine Learning Research*, vol. 3, pp. 993–1022, 2003.

[9] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in *Proc. Conf. North American Chapter of the Association for Computational Linguistics (NAACL-HLT)*, 2019, pp. 4171–4186.

[10] S. Lloyd, "Least squares quantization in PCM," *IEEE Transactions on Information Theory*, vol. 28, no. 2, pp. 129–137, 1982.

[11] D. Arthur and S. Vassilvitskii, "k-means++: The advantages of careful seeding," in *Proc. 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, 2007, pp. 1027–1035.

[12] J. H. Ward, Jr., "Hierarchical grouping to optimize an objective function," *Journal of the American Statistical Association*, vol. 58, no. 301, pp. 236–244, 1963.

[13] C. D. Manning, P. Raghavan, and H. Schütze, *Introduction to Information Retrieval*. Cambridge, U.K.: Cambridge University Press, 2008.

[14] A. Strehl and J. Ghosh, "Cluster ensembles: A knowledge reuse framework for combining multiple partitions," *Journal of Machine Learning Research*, vol. 3, pp. 583–617, 2002.

[15] L. Hubert and P. Arabie, "Comparing partitions," *Journal of Classification*, vol. 2, no. 1, pp. 193–218, 1985.

[16] P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," *Journal of Computational and Applied Mathematics*, vol. 20, pp. 53–65, 1987.

[17] P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis, W.-t. Yih, T. Rocktäschel, S. Riedel, and D. Kiela, "Retrieval-augmented generation for knowledge-intensive NLP tasks," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, 2020, pp. 9459–9474.

[18] L. McInnes, J. Healy, and J. Melville, "UMAP: Uniform manifold approximation and projection for dimension reduction," *arXiv preprint arXiv:1802.03426*, 2018.

[19] L. van der Maaten and G. Hinton, "Visualizing data using t-SNE," *Journal of Machine Learning Research*, vol. 9, pp. 2579–2605, 2008.
