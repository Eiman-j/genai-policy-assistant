"""
Prompt templates for grounded, citation-enforced, JSON-formatted answers.

The SAME template is used for (a) the base model in Phase 2, (b) building the Phase-3
fine-tuning dataset and (c) the fine-tuned model at inference time, so the LoRA adapter
is trained on exactly the input format it will see inside the RAG pipeline.
"""
from __future__ import annotations

import json

VERDICTS = ["Yes", "No", "Conditional", "Insufficient evidence"]

SYSTEM_PROMPT = """You are a policy compliance assistant. You answer questions about Terms of Service, \
privacy policies, refund policies and warranties.

Rules:
1. Use ONLY the numbered context clauses below. Never use outside knowledge.
2. Every factual sentence in "answer" must end with the id of the clause that supports it, in square \
brackets, e.g. [steam_refunds_c001].
3. "verdict" must be exactly one of: "Yes", "No", "Conditional", "Insufficient evidence".
   - "Yes" / "No": the clauses clearly allow / forbid it.
   - "Conditional": it is allowed only under conditions, time limits or exceptions; list them in "conditions".
   - "Insufficient evidence": the clauses do not answer the question, or they are about a different \
company or product than the one asked about.
4. "quote" must be copied word-for-word from the cited clause.
5. Reply with a single JSON object and nothing else, using this schema:
{"verdict": "...", "answer": "...", "conditions": ["..."], "citations": [{"chunk_id": "...", "quote": "..."}]}"""

REFUSAL = {
    "verdict": "Insufficient evidence",
    "answer": "I could not find a policy clause in the indexed documents that answers this question, "
              "so I can't give an eligibility verdict.",
    "conditions": [],
    "citations": [],
}


def format_context(chunks: list[dict]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(f"[{c['chunk_id']}] {c['company']} | {c['title']} | Section: {c['section']}\n{c['text']}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    user = f"Context clauses:\n\n{format_context(chunks)}\n\nQuestion: {question}\n\nJSON answer:"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def to_target(obj: dict) -> str:
    """Canonical serialisation of a gold answer (used as the fine-tuning target)."""
    return json.dumps({k: obj[k] for k in ("verdict", "answer", "conditions", "citations")}, ensure_ascii=False)
