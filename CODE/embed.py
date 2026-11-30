"""Phase 02 - build both document representations for both text versions.

TF-IDF + LSA : lowercase, stop-word removal, WordNet lemmatization -> TF-IDF
               -> TruncatedSVD (100-d) -> L2 normalised.
SBERT        : all-MiniLM-L6-v2 (384-d), zero-shot, text left unchanged,
               L2 normalised.
Runtime and memory of every step go to EVALUATIONS/results/embed_log.json.
"""
import argparse
import re

import nltk
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

import config as C
from utils import load_json, save_json, track

TOKEN_RE = re.compile(r"[a-z][a-z]+")


def get_lemmatizer():
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    from nltk.stem import WordNetLemmatizer
    return WordNetLemmatizer()


def make_analyzer():
    lem = get_lemmatizer()
    cache = {}

    def analyze(doc):
        out = []
        for tok in TOKEN_RE.findall(doc.lower()):
            if tok in ENGLISH_STOP_WORDS:
                continue
            if tok not in cache:
                cache[tok] = lem.lemmatize(tok)
            out.append(cache[tok])
        return out

    return analyze


def tfidf_lsa(texts, text_version, log):
    vec = TfidfVectorizer(analyzer=make_analyzer(), max_features=C.TFIDF_MAX_FEATURES,
                          min_df=C.TFIDF_MIN_DF, max_df=C.TFIDF_MAX_DF, sublinear_tf=True)
    with track(log, f"tfidf_lsa_{text_version}"):
        X = vec.fit_transform(texts)
        svd = TruncatedSVD(n_components=C.LSA_DIM, random_state=C.RANDOM_STATE)
        Z = normalize(svd.fit_transform(X))
    log[f"tfidf_lsa_{text_version}"].update(
        vocab_size=len(vec.vocabulary_),
        lsa_explained_variance=round(float(svd.explained_variance_ratio_.sum()), 4))
    return Z.astype(np.float32)


def sbert(texts, text_version, log):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(C.SBERT_MODEL)
    with track(log, f"sbert_{text_version}"):
        Z = model.encode(texts, batch_size=C.SBERT_BATCH, show_progress_bar=True,
                         normalize_embeddings=True, convert_to_numpy=True)
    log[f"sbert_{text_version}"].update(device=str(model.device),
                                        max_seq_length=model.max_seq_length)
    return Z.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", nargs="+", default=C.REPRESENTATIONS)
    args = ap.parse_args()

    docs = pd.read_json(C.PROCESSED_DIR / "docs.jsonl", lines=True)
    log_path = C.RESULTS_DIR / "embed_log.json"
    log = load_json(log_path)
    for text in C.TEXT_VERSIONS:
        texts = docs[text].fillna("").tolist()
        for rep in args.reps:
            print(f"Embedding {rep} / {text} ...")
            Z = (tfidf_lsa if rep == "tfidf_lsa" else sbert)(texts, text, log)
            np.save(C.emb_path(rep, text), Z)
            print(f"  shape {Z.shape}")
            save_json(log, log_path)


if __name__ == "__main__":
    main()
