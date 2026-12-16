"""
Section-aware chunking with overlap.

Every chunk stays inside ONE section of ONE document (we never glue the end of the
"Refunds" section to the start of "Privacy"), so a citation always points at a single
clause area.  Long sections are cut into windows of ~`max_words` words on sentence
boundaries, with `overlap_words` words repeated between consecutive windows so a
clause split across a boundary is still fully contained in at least one chunk.

Chunk metadata:
  chunk_id     "<doc_id>_c<NNN>"   (stable for a fixed snapshot + chunk settings)
  doc_id, company, policy_type, title, url
  section_id   "sNN"  -> plays the role of the "page number" for HTML policies
  section      section heading
  text         chunk text
"""
from __future__ import annotations

import json
import re
from pathlib import Path

SENT_SPLIT = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(\"'•\-])|\n+")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text) if s and s.strip()]


def chunk_section(text: str, max_words: int = 180, overlap_words: int = 40) -> list[str]:
    sents = _sentences(text)
    chunks, cur, cur_len = [], [], 0
    for s in sents:
        n = len(s.split())
        if cur and cur_len + n > max_words:
            chunks.append(" ".join(cur))
            # carry the last sentences (up to overlap_words) into the next chunk
            keep, k_len = [], 0
            for prev in reversed(cur):
                if k_len + len(prev.split()) > overlap_words:
                    break
                keep.insert(0, prev)
                k_len += len(prev.split())
            cur, cur_len = keep, k_len
        cur.append(s)
        cur_len += n
    if cur:
        tail = " ".join(cur)
        # don't emit a tail that is entirely overlap from the previous chunk
        if not chunks or not chunks[-1].endswith(tail):
            chunks.append(tail)
    # a single very long "sentence" (bullet dump) -> hard split by words
    out = []
    for c in chunks:
        words = c.split()
        if len(words) <= max_words * 1.5:
            out.append(c)
        else:
            step = max_words - overlap_words
            out += [" ".join(words[i: i + max_words]) for i in range(0, len(words), step)]
    return out


def build_chunks(snapshot_path: str | Path, max_words: int = 180, overlap_words: int = 40,
                 min_words: int = 12) -> list[dict]:
    with open(snapshot_path, encoding="utf-8") as f:
        snap = json.load(f)
    chunks = []
    for doc in snap["documents"]:
        n = 0
        for sec in doc["sections"]:
            for piece in chunk_section(sec["text"], max_words, overlap_words):
                if len(piece.split()) < min_words:
                    continue
                chunks.append({
                    "chunk_id": f"{doc['doc_id']}_c{n:03d}",
                    "doc_id": doc["doc_id"], "company": doc["company"],
                    "policy_type": doc["policy_type"], "title": doc["title"], "url": doc["url"],
                    "section_id": sec["section_id"], "section": sec["heading"], "text": piece,
                })
                n += 1
    return chunks


def chunk_header(c: dict) -> str:
    """Short contextual header prepended to the text before embedding / BM25 indexing."""
    return f"{c['company']} {c['title']} - {c['section']}"


def citation_label(c: dict) -> str:
    """Human-readable [Doc, Section] label used in the UI and the report."""
    return f"[{c['title']}, {c['section']}]"
