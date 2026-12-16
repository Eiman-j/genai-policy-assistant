"""
Evaluation benchmark loader.

Each benchmark item stores the gold evidence as (gold_doc, evidence phrases) instead of
hard-coded chunk ids.  `resolve_gold` maps the phrases to chunk ids for the CURRENT
chunking settings, so the benchmark stays valid if you re-chunk with another size
(needed for the chunk-size ablation).

Item fields:
  id, question
  type            in_scope | edge | out_of_scope
  gold_verdict    Yes | No | Conditional | Insufficient evidence
  gold_doc        doc_id holding the answer (null for out_of_scope)
  evidence        list of short phrases copied from the policy text
  exceptions      keywords of conditions/exceptions a complete answer must mention
  reference       short reference answer (for ROUGE / BERTScore)
"""
from __future__ import annotations

import json
import re
from pathlib import Path


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def load_benchmark(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_gold(items: list[dict], chunks: list[dict]) -> list[dict]:
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    out = []
    for it in items:
        gold = []
        for c in by_doc.get(it.get("gold_doc") or "", []):
            t = _norm(c["text"])
            if any(_norm(p) in t for p in it.get("evidence", [])):
                gold.append(c["chunk_id"])
        out.append({**it, "gold_chunks": gold})
    return out
