"""Help-centre index and the four retrievers."""
import json
import re
from functools import lru_cache

import chromadb
import numpy as np
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from app import llm

STORE, COLLECTION, RRF_K = "chroma_store", "help_center", 60


def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def corpus():
    docs = json.load(open("data/help_center.json"))
    ids = [d["doc_id"] for d in docs]
    return ids, [f"{d['doc_id']}: {d['text']}" for d in docs], {d["doc_id"]: d["text"] for d in docs}


@lru_cache(maxsize=1)
def _embedder():
    if llm.USE_HF:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(llm.EMBED_NAME)
        return lambda texts: model.encode(texts, normalize_embeddings=True)
    # TF-IDF stand-in for the dense model (L2-normalised by default)
    vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, stop_words=list(ENGLISH_STOP_WORDS),
                          sublinear_tf=True).fit(corpus()[1])
    return lambda texts: vec.transform(texts).toarray()


def embed(texts: list) -> np.ndarray:
    return np.asarray(_embedder()(texts), dtype=np.float32)


def client():
    return chromadb.PersistentClient(path=STORE, settings=Settings(anonymized_telemetry=False))


def build_index():
    ids, strings, _ = corpus()
    vectors = embed(strings)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    c = client()
    if COLLECTION in [x.name for x in c.list_collections()]:
        c.delete_collection(COLLECTION)
    col = c.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
    col.add(ids=ids, documents=strings, embeddings=vectors,
            metadatas=[{"category": i.split("-")[1]} for i in ids])
    return col, vectors.shape


def dense(query: str, n: int = 10, where: dict | None = None) -> list:
    """[(doc_id, cosine similarity)], best first. A query with no known terms scores 0."""
    q = embed([query])
    if np.linalg.norm(q) == 0:
        return []
    col = client().get_collection(COLLECTION, embedding_function=None)
    res = col.query(query_embeddings=q, n_results=n, where=where)
    pairs = [(i, 1 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0]) if 1 - float(d) > 1e-6]
    return sorted(pairs, key=lambda t: (-round(t[1], 6), t[0]))


def bm25(query: str, n: int = 10) -> list:
    ids, strings, _ = corpus()
    scores = BM25Okapi([tokenize(s) for s in strings]).get_scores(tokenize(query))
    ranked = sorted(zip(ids, scores), key=lambda t: (-t[1], t[0]))
    return [(i, float(s)) for i, s in ranked if s > 0][:n]


def hybrid(query: str, n: int = 10) -> list:
    """Reciprocal rank fusion of the top 10 of dense and BM25."""
    fused = {}
    for ranking in (dense(query, 10), bm25(query, 10)):
        for rank, (doc, _) in enumerate(ranking, 1):
            fused[doc] = fused.get(doc, 0.0) + 1 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda t: (-t[1], t[0]))[:n]


def reranked(query: str, n: int = 10) -> list:
    """Cross-encoder over the hybrid top 10; identical to hybrid when no cross-encoder is loaded."""
    top = hybrid(query, 10)
    if not llm.USE_HF or not top:
        return top[:n]
    from sentence_transformers import CrossEncoder
    texts = dict(zip(corpus()[0], corpus()[1]))
    scores = CrossEncoder(llm.RERANK_NAME).predict([(query, texts[i]) for i, _ in top])
    return sorted([(i, float(s)) for (i, _), s in zip(top, scores)], key=lambda t: -t[1])[:n]


RETRIEVERS = {"dense": dense, "bm25": bm25, "hybrid": hybrid, "reranked": reranked}
