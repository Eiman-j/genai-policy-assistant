"""Robust JSON extraction + schema validation for LLM outputs."""
from __future__ import annotations

import json
import re

from .prompts import VERDICTS

CITE_RE = re.compile(r"\[([A-Za-z0-9_\-]+_c\d{3})\]")


def extract_json(text: str) -> tuple[dict | None, bool]:
    """Returns (parsed_object_or_None, strict_ok).

    strict_ok is True only when the raw output (after stripping code fences/whitespace)
    is a single valid JSON object - that is what "format compliance" measures.  When it
    is not, we still try to recover an object (first balanced {...}, trailing commas)
    so the pipeline can keep going, but the response counts as non-compliant.
    """
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        return (obj, True) if isinstance(obj, dict) else (None, False)
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(raw)):
            ch = raw[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = raw[start: i + 1]
                    for fix in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
                        try:
                            obj = json.loads(fix)
                            if isinstance(obj, dict):
                                return obj, False
                        except json.JSONDecodeError:
                            continue
                    break
        start = raw.find("{", start + 1)
    return None, False


def schema_errors(obj: dict | None) -> list[str]:
    if obj is None:
        return ["not valid JSON"]
    errs = []
    for key, typ in (("verdict", str), ("answer", str), ("conditions", list), ("citations", list)):
        if key not in obj:
            errs.append(f"missing '{key}'")
        elif not isinstance(obj[key], typ):
            errs.append(f"'{key}' should be {typ.__name__}")
    if isinstance(obj.get("verdict"), str) and obj["verdict"] not in VERDICTS:
        errs.append(f"invalid verdict '{obj['verdict']}'")
    for c in obj.get("citations", []) if isinstance(obj.get("citations"), list) else []:
        if not (isinstance(c, dict) and isinstance(c.get("chunk_id"), str) and isinstance(c.get("quote", ""), str)):
            errs.append("citation entries must be {chunk_id, quote}")
            break
    return errs


def normalise_verdict(v) -> str:
    if not isinstance(v, str):
        return "Invalid"
    s = v.strip().lower()
    if s.startswith("yes"):
        return "Yes"
    if s.startswith("no"):
        return "No"
    if s.startswith("cond") or "depend" in s:
        return "Conditional"
    if "insufficient" in s or "not enough" in s or "unknown" in s:
        return "Insufficient evidence"
    return "Invalid"


def cited_ids(obj: dict | None) -> list[str]:
    """All chunk ids the answer cites: inline [ids] in 'answer' + the citations list."""
    if not obj:
        return []
    ids = CITE_RE.findall(obj.get("answer", "") if isinstance(obj.get("answer"), str) else "")
    for c in obj.get("citations", []) if isinstance(obj.get("citations"), list) else []:
        if isinstance(c, dict) and isinstance(c.get("chunk_id"), str):
            ids.append(c["chunk_id"].strip("[] "))
        elif isinstance(c, str):
            ids.append(c.strip("[] "))
    seen, out = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out
