"""
Hybrid retrieval = dense (bge-small-en-v1.5 + FAISS inner-product index)
                 + sparse (BM25 Okapi), fused with a weighted sum of normalised scores.

Guardrail: `max_dense` (the best cosine similarity between the query and any chunk
that survives the filters) is returned with every result.  The pipeline refuses to
answer ("Insufficient evidence") when it is below a threshold tuned on the benchmark
(see 04_rag_pipeline.ipynb, "threshold calibration").
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .chunking import chunk_header

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# bge models expect this instruction in front of *queries* (not passages).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

STOPWORDS = set("""a an the and or of to in on for with by at from as is are was were be been being it its this that
these those i me my you your we our us they them their he she his her do does did can could may might will would
shall should if then than so not no yes what which who whom how when where why there here about into over under
""".split())

# Aliases so "Can I return my iPhone to the Apple Store?" restricts retrieval to Apple documents.
COMPANY_ALIASES = {
    "Steam": ["steam", "valve"], "Apple": ["apple", "iphone", "ipad", "mac", "macbook", "airpods"],
    "IKEA": ["ikea"], "Epic Games": ["epic games", "epic store", "fortnite"], "Adobe": ["adobe", "photoshop",
    "creative cloud", "acrobat"], "Patagonia": ["patagonia"], "Netflix": ["netflix"], "Spotify": ["spotify"],
    "Google": ["google", "gmail", "youtube"], "Microsoft": ["microsoft", "xbox", "outlook", "onedrive", "skype"],
    "Dropbox": ["dropbox"], "GitHub": ["github"], "Discord": ["discord"], "Reddit": ["reddit"],
    "Etsy": ["etsy"], "Shopify": ["shopify"], "Mozilla": ["mozilla", "firefox"],
}


def bm25_tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def detect_companies(query: str, known: set[str]) -> list[str]:
    q = query.lower()
    hits = []
    for comp, aliases in COMPANY_ALIASES.items():
        if comp in known and any(re.search(rf"\b{re.escape(a)}\b", q) for a in aliases):
            hits.append(comp)
    return hits


class HybridRetriever:
    def __init__(self, chunks: list[dict], embed_model: str = EMBED_MODEL, device: str | None = None,
                 embeddings: np.ndarray | None = None):
        import faiss
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        self.chunks = chunks
        self.by_id = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        self.companies = {c["company"] for c in chunks}
        self.encoder = SentenceTransformer(embed_model, device=device)
        passages = [f"{chunk_header(c)}\n{c['text']}" for c in chunks]
        if embeddings is None:
            embeddings = self.encoder.encode(passages, batch_size=64, normalize_embeddings=True,
                                             show_progress_bar=True, convert_to_numpy=True)
        self.emb = embeddings.astype("float32")
        # Normalised vectors + inner product == cosine similarity.
        self.index = faiss.IndexFlatIP(self.emb.shape[1])
        self.index.add(self.emb)
        self.bm25 = BM25Okapi([bm25_tokenize(p) for p in passages])

    # ---------------------------------------------------------------- persistence
    def save(self, out_dir: str | Path):
        import faiss

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "embeddings.npy", self.emb)
        faiss.write_index(self.index, str(out / "faiss.index"))
        with open(out / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False)

    @classmethod
    def load(cls, out_dir: str | Path, **kw):
        out = Path(out_dir)
        with open(out / "chunks.json", encoding="utf-8") as f:
            chunks = json.load(f)
        return cls(chunks, embeddings=np.load(out / "embeddings.npy"), **kw)

    # ---------------------------------------------------------------- scoring
    def dense_scores(self, query: str) -> np.ndarray:
        q = self.encoder.encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True)
        return (self.emb @ q[0]).astype("float32")      # cosine similarity for every chunk, shape (N,)

    def bm25_scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(bm25_tokenize(query)), dtype="float32")

    def search(self, query: str, k: int = 5, mode: str = "hybrid", alpha: float = 0.6,
               company_filter: bool = True) -> dict:
        """mode: dense | bm25 | hybrid.   alpha = weight of the dense score in hybrid mode.

        Returns {"hits": [chunk + scores], "max_dense": float, "companies": [...]}.
        """
        dense = self.dense_scores(query)
        allowed = np.ones(len(self.chunks), dtype=bool)
        comps = detect_companies(query, self.companies) if company_filter else []
        if comps:
            allowed = np.array([c["company"] in comps for c in self.chunks])

        if mode == "dense":
            score = dense.copy()
        elif mode == "bm25":
            score = self.bm25_scores(query)
        else:
            bm = self.bm25_scores(query)
            # min-max normalise BM25 over the allowed set so both scores live in [0, 1]
            sub = bm[allowed]
            bm_n = (bm - sub.min()) / (sub.max() - sub.min() + 1e-9)
            score = alpha * dense + (1 - alpha) * bm_n
        score = np.where(allowed, score, -np.inf)
        top = np.argsort(-score)[:k]
        hits = []
        for rank, i in enumerate(top, 1):
            if not np.isfinite(score[i]):
                break
            hits.append({**self.chunks[i], "rank": rank, "score": float(score[i]), "dense": float(dense[i])})
        max_dense = float(dense[allowed].max()) if allowed.any() else 0.0
        return {"hits": hits, "max_dense": max_dense, "companies": comps}


# ---------------------------------------------------------------- retrieval metrics
def recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int) -> float:
    if not gold_ids:
        return float("nan")
    return float(any(g in retrieved_ids[:k] for g in gold_ids))


def reciprocal_rank(retrieved_ids: list[str], gold_ids: list[str]) -> float:
    for r, cid in enumerate(retrieved_ids, 1):
        if cid in gold_ids:
            return 1.0 / r
    return 0.0
