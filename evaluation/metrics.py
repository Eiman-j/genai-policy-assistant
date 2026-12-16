"""
Track-2 evaluation metrics (Base RAG vs LoRA RAG).

Per question:
  json_ok             output is one valid JSON object that passes the schema
  verdict_correct     predicted verdict == gold verdict (Yes / No / Conditional / Insufficient evidence)
  cite_precision      |cited ∩ gold chunks| / |cited|          (exact clause-level citation precision)
  cite_section_prec   same, but a citation counts if it is in the gold (doc, section)
  cite_recall         1 if at least one gold chunk is cited
  quote_accuracy      share of quotes found verbatim in the cited clause
  exception_recall    share of the gold exception keywords mentioned in conditions/answer
  missed_exception    1 if any gold exception keyword is missing
  claim_support       share of answer sentences supported by their cited clause (verify.py)
  hallucinated_cites  number of cited ids that were not in the retrieved context
  rougeL              ROUGE-L F1 against the reference answer
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd


def _tok(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def rouge_l(pred: str, ref: str) -> float:
    a, b = _tok(re.sub(r"\[[^\]]+\]", "", pred or "")), _tok(ref)
    if not a or not b:
        return 0.0
    # LCS dynamic programme
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def score_item(item: dict, res: dict, lookup: dict) -> dict:
    gold_v = item["gold_verdict"]
    gold = set(item.get("gold_chunks", []))
    gold_secs = {(lookup[c]["doc_id"], lookup[c]["section_id"]) for c in gold if c in lookup}
    cited = res.get("cited", [])
    obj = res.get("parsed") or {}
    row = {
        "id": item["id"], "type": item["type"], "gold_verdict": gold_v, "pred_verdict": res.get("verdict"),
        "json_ok": float(bool(res.get("json_ok"))),
        "verdict_correct": float(res.get("verdict") == gold_v),
        "refused": float(res.get("verdict") == "Insufficient evidence"),
        "refused_by_threshold": float(res.get("refused_by") == "threshold"),
        "hallucinated_cites": len(res.get("hallucinated_citations", [])),
        "latency_s": res.get("latency_s", 0.0),
    }
    if gold_v != "Insufficient evidence" and gold:
        row["cite_precision"] = (len([c for c in cited if c in gold]) / len(cited)) if cited else 0.0
        row["cite_section_prec"] = (len([c for c in cited if c in lookup and
                                         (lookup[c]["doc_id"], lookup[c]["section_id"]) in gold_secs]) / len(cited)
                                    ) if cited else 0.0
        row["cite_recall"] = float(any(c in gold for c in cited))
    exc = item.get("exceptions") or []
    if exc and gold_v != "Insufficient evidence":
        text = " ".join([obj.get("answer", "") if isinstance(obj.get("answer"), str) else ""] +
                        [str(c) for c in (obj.get("conditions") or []) if isinstance(obj.get("conditions"), list)]).lower()
        hit = [e for e in exc if e.lower() in text]
        row["exception_recall"] = len(hit) / len(exc)
        row["missed_exception"] = float(len(hit) < len(exc))
    ver = res.get("verification") or {}
    if ver.get("claim_support_rate") is not None:
        row["claim_support"] = ver["claim_support_rate"]
    if ver.get("quote_accuracy") is not None:
        row["quote_accuracy"] = ver["quote_accuracy"]
    if gold_v != "Insufficient evidence":
        row["rougeL"] = rouge_l(obj.get("answer", "") if isinstance(obj.get("answer"), str) else "",
                                item.get("reference", ""))
    return row


SUMMARY_COLS = [
    ("json_ok", "JSON schema compliance", "all"),
    ("verdict_correct", "Eligibility accuracy (answerable)", "answerable"),
    ("verdict_correct", "Refusal accuracy (unanswerable)", "unanswerable"),
    ("cite_precision", "Exact clause citation precision", "answerable"),
    ("cite_section_prec", "Section-level citation precision", "answerable"),
    ("cite_recall", "Gold clause cited (recall)", "answerable"),
    ("quote_accuracy", "Verbatim quote accuracy", "answerable"),
    ("claim_support", "Claim-level support (faithfulness)", "answerable"),
    ("exception_recall", "Exception recall", "answerable"),
    ("missed_exception", "Missed-exception rate (lower=better)", "answerable"),
    ("rougeL", "ROUGE-L vs reference", "answerable"),
    ("hallucinated_cites", "Hallucinated citations / query", "all"),
    ("latency_s", "Generation latency (s)", "all"),
]


def summarise(df: pd.DataFrame) -> pd.Series:
    out = {}
    ans = df[df["gold_verdict"] != "Insufficient evidence"]
    una = df[df["gold_verdict"] == "Insufficient evidence"]
    for col, name, subset in SUMMARY_COLS:
        sub = {"all": df, "answerable": ans, "unanswerable": una}[subset]
        out[name] = float(sub[col].mean()) if col in sub and sub[col].notna().any() else math.nan
    return pd.Series(out)


def confusion(df: pd.DataFrame) -> pd.DataFrame:
    labels = ["Yes", "No", "Conditional", "Insufficient evidence", "Invalid"]
    m = pd.crosstab(pd.Categorical(df["gold_verdict"], labels), pd.Categorical(df["pred_verdict"], labels),
                    rownames=["gold"], colnames=["predicted"], dropna=False)
    return m


def bootstrap_ci(values, n=2000, seed=0):
    """95% bootstrap confidence interval of the mean (for the report tables)."""
    v = np.asarray([x for x in values if not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if len(v) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
