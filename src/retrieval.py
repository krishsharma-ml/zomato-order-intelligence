import json
import re
from functools import lru_cache

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

EMB_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
STORE = "chroma_store"
COLLECTION = "help_center"


def load_docs():
    return json.load(open("data/help_center.json", encoding="utf-8"))


def load_golden():
    return json.load(open("data/golden_set.json", encoding="utf-8"))


def indexed(doc):
    """The string that every retriever and the guardrail index: '<doc_id>: <text>'."""
    return f'{doc["doc_id"]}: {doc["text"]}'


@lru_cache(maxsize=1)
def embedder():
    return SentenceTransformer(EMB_MODEL)


@lru_cache(maxsize=1)
def cross_encoder():
    return CrossEncoder(CE_MODEL)


def embed(texts):
    return embedder().encode(list(texts), normalize_embeddings=True)


@lru_cache(maxsize=1)
def collection():
    return chromadb.PersistentClient(path=STORE).get_collection(COLLECTION)


def dense(query, k=10):
    """[(doc_id, cosine similarity)], similarity = 1 - distance on the cosine collection."""
    res = collection().query(query_embeddings=embed([query]).tolist(), n_results=k)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())      # ZPOL-GC-04 -> zpol, gc, 04


@lru_cache(maxsize=1)
def _bm25():
    docs = load_docs()
    return BM25Okapi([tokens(indexed(d)) for d in docs]), [d["doc_id"] for d in docs]


def bm25(query, k=10):
    """Only documents with a positive score are returned."""
    model, ids = _bm25()
    scores = model.get_scores(tokens(query))
    order = np.argsort(-scores, kind="stable")[:k]
    return [(ids[i], float(scores[i])) for i in order if scores[i] > 0]


def rrf(dense_ids, bm25_ids, k=60, top=10):
    """Reciprocal rank fusion: 1/(k + rank_dense) + 1/(k + rank_bm25), top 10 of each list."""
    score = {}
    for lst in (dense_ids[:10], bm25_ids[:10]):
        for rank, doc_id in enumerate(lst, start=1):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [i for i, _ in sorted(score.items(), key=lambda t: (-t[1], t[0]))][:top]


def rerank(query, ids):
    by_id = {d["doc_id"]: indexed(d) for d in load_docs()}
    scores = cross_encoder().predict([(query, by_id[i]) for i in ids])
    return [i for i, _ in sorted(zip(ids, scores), key=lambda t: -t[1])]


def retrieve_all(query):
    d = [i for i, _ in dense(query)]
    b = [i for i, _ in bm25(query)]
    h = rrf(d, b)
    return {"dense": d, "bm25": b, "hybrid": h, "hybrid+cross-encoder": rerank(query, h)}