"""Vector / document store for JDs, responsibilities, rubrics, PoC briefs, KT docs and module descriptions.

Prototype: TF-IDF (word 1-2 grams) vectors + cosine similarity, persisted with full metadata
(doc_id, doc_type, version, source content hash, chunk text). Deterministic and offline, so results are
reproducible in grading. Production swap: an embedding model (e.g. bge/text-embedding-3) + pgvector or
Azure AI Search, behind the same `upsert / search` interface.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from pipeline.common import VECTOR_DIR, write_json


class VectorStore:
    def __init__(self):
        self.chunks: list[dict] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None

    def upsert(self, doc_id: str, doc_type: str, text: str, **meta):
        self.chunks = [c for c in self.chunks if not (c["doc_id"] == doc_id and c["text"] == text)]
        self.chunks.append({"doc_id": doc_id, "doc_type": doc_type, "text": text, **meta})

    def build(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1)
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in self.chunks])
        return self

    def search(self, query: str, k: int = 3, doc_type: str | None = None, where: dict | None = None) -> list[dict]:
        if self.vectorizer is None:
            self.build()
        q = self.vectorizer.transform([query])
        sims = (self.matrix @ q.T).toarray().ravel()
        idx = np.argsort(-sims)
        out = []
        for i in idx:
            c = self.chunks[i]
            if doc_type and c["doc_type"] != doc_type:
                continue
            if where and any(c.get(k2) != v for k2, v in where.items()):
                continue
            out.append({**c, "similarity": round(float(sims[i]), 4)})
            if len(out) >= k:
                break
        return out

    def save(self):
        VECTOR_DIR.mkdir(parents=True, exist_ok=True)
        with open(VECTOR_DIR / "index.pkl", "wb") as f:
            pickle.dump({"chunks": self.chunks, "vectorizer": self.vectorizer, "matrix": self.matrix}, f)
        write_json(VECTOR_DIR / "catalog.json", {"n_chunks": len(self.chunks),
                                                 "by_type": _count(self.chunks), "embedding": "tfidf-1-2gram",
                                                 "chunks": [{k: v for k, v in c.items() if k != "text"} for c in self.chunks]})

    @classmethod
    def load(cls) -> "VectorStore":
        vs = cls()
        with open(VECTOR_DIR / "index.pkl", "rb") as f:
            d = pickle.load(f)
        vs.chunks, vs.vectorizer, vs.matrix = d["chunks"], d["vectorizer"], d["matrix"]
        return vs


def _count(chunks):
    out = {}
    for c in chunks:
        out[c["doc_type"]] = out.get(c["doc_type"], 0) + 1
    return out


if __name__ == "__main__":
    print(json.dumps(VectorStore.load().search("weekly data quality summary for finance", k=3), indent=2, default=str))
