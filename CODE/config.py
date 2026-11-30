"""Shared settings and paths for the whole pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "DATA"
PROCESSED_DIR = DATA_DIR / "processed"     # cleaned / raw text + labels (git-ignored)
EMB_DIR = DATA_DIR / "embeddings"          # .npy vectors + cluster labels (git-ignored)

EVAL_DIR = ROOT / "EVALUATIONS"
RESULTS_DIR = EVAL_DIR / "results"
FIG_DIR = EVAL_DIR / "figures"
DASH_DIR = EVAL_DIR / "dashboard"

for d in (PROCESSED_DIR, EMB_DIR, RESULTS_DIR, FIG_DIR, DASH_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- experimental factors -------------------------------------------------
TEXT_VERSIONS = ["raw", "cleaned"]
REPRESENTATIONS = ["tfidf_lsa", "sbert"]
ALGORITHMS = ["kmeans", "ward"]
K_FIXED = 20
K_RANGE = list(range(5, 41))               # k grid for Elbow / Silhouette / merge gap

# --- representation settings ---------------------------------------------
LSA_DIM = 100
TFIDF_MAX_FEATURES = 50_000
TFIDF_MIN_DF = 3
TFIDF_MAX_DF = 0.5
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SBERT_BATCH = 64

# --- clustering / evaluation settings ------------------------------------
SEEDS = [0, 1, 2, 3, 4]                    # K-Means runs; report mean ± std
KMEANS_N_INIT = 1                          # one k-means++ init per seed, so std reflects seed variance
SILHOUETTE_SAMPLE = 5000                   # cosine silhouette on a fixed random sample
PRECISION_AT = 10
RANDOM_STATE = 42

# Topic pairs used for error analysis (close vs unrelated topics)
CLOSE_PAIR = ("comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware")
FAR_PAIR = ("misc.forsale", "soc.religion.christian")


def emb_path(rep: str, text: str) -> Path:
    return EMB_DIR / f"{rep}_{text}.npy"
