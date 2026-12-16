"""
Automated claim-level citation verification (bonus feature).

For each sentence ("claim") of the generated answer we look at the clause ids it cites
and check that the cited clause actually supports it:

  lexical support  = fraction of the claim's content words found in the cited clause
  semantic support = max cosine similarity between the claim and any sentence of the
                     cited clause (bge-small embeddings, optional)

A claim is SUPPORTED if lexical >= 0.5 or semantic >= 0.75.  We also check each
"quote" is really present in the clause it is attributed to (exact-clause citation).
"""
from __future__ import annotations

import re

from .output_parsing import CITE_RE

_STOP = set("a an the and or of to in on for with by at from as is are be it its this that you your we our "
            "us they can may will not no if any all".split())


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def _content_words(s: str) -> set[str]:
    return {w for w in _norm(s).split() if w not in _STOP and len(w) > 2}


def split_claims(answer: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", answer.strip())
    return [p for p in parts if len(_content_words(CITE_RE.sub("", p))) >= 2]


def quote_in_chunk(quote: str, chunk_text: str, min_recall: float = 0.9) -> bool:
    q, t = _norm(quote), _norm(chunk_text)
    if not q:
        return False
    if q in t:
        return True
    qw = q.split()
    return len(qw) >= 4 and sum(w in set(t.split()) for w in qw) / len(qw) >= min_recall


def verify_answer(obj: dict, chunk_lookup: dict[str, dict], encoder=None,
                  lexical_thr: float = 0.5, semantic_thr: float = 0.75) -> dict:
    claims = split_claims(obj.get("answer", "") if isinstance(obj.get("answer"), str) else "")
    results = []
    for claim in claims:
        ids = [i for i in CITE_RE.findall(claim) if i in chunk_lookup]
        text = CITE_RE.sub("", claim).strip()
        cw = _content_words(text)
        best_lex, best_sem = 0.0, 0.0
        for cid in ids:
            chunk = chunk_lookup[cid]["text"]
            best_lex = max(best_lex, len(cw & _content_words(chunk)) / max(1, len(cw)))
            if encoder is not None:
                sents = [s for s in re.split(r"(?<=[.!?;])\s+", chunk) if len(s.split()) > 3] or [chunk]
                emb = encoder.encode([text] + sents, normalize_embeddings=True, convert_to_numpy=True)
                best_sem = max(best_sem, float((emb[1:] @ emb[0]).max()))
        results.append({"claim": text, "cited": ids, "lexical": round(best_lex, 3), "semantic": round(best_sem, 3),
                        "supported": bool(ids) and (best_lex >= lexical_thr or best_sem >= semantic_thr)})
    quotes = []
    for c in obj.get("citations", []) if isinstance(obj.get("citations"), list) else []:
        if isinstance(c, dict) and c.get("quote"):
            cid = str(c.get("chunk_id", "")).strip("[] ")
            ok = cid in chunk_lookup and quote_in_chunk(c["quote"], chunk_lookup[cid]["text"])
            quotes.append({"chunk_id": cid, "quote": c["quote"], "found": ok})
    n = len(results)
    return {
        "claims": results,
        "quotes": quotes,
        "claim_support_rate": (sum(r["supported"] for r in results) / n) if n else None,
        "quote_accuracy": (sum(q["found"] for q in quotes) / len(quotes)) if quotes else None,
    }
