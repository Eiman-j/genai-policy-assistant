"""
End-to-end RAG pipeline:

 question
   -> HybridRetriever.search (BM25 + dense, company filter)
   -> guardrail 1: max dense similarity < threshold  => "Insufficient evidence" (no LLM call)
   -> prompt with numbered context clauses (prompts.build_messages)
   -> LLM (base or + LoRA adapter)
   -> JSON extraction + schema check
   -> guardrail 2: drop citations to clauses that were not retrieved
   -> claim-level citation verification
"""
from __future__ import annotations

import copy

from .output_parsing import cited_ids, extract_json, normalise_verdict, schema_errors
from .prompts import REFUSAL, build_messages
from .verify import verify_answer

DEFAULT_THRESHOLD = 0.55  # re-calibrated in 04_rag_pipeline.ipynb; see benchmark sweep


class PolicyRAG:
    def __init__(self, retriever, llm=None, k: int = 5, threshold: float = DEFAULT_THRESHOLD,
                 mode: str = "hybrid", alpha: float = 0.6):
        self.retriever, self.llm = retriever, llm
        self.k, self.threshold, self.mode, self.alpha = k, threshold, mode, alpha
        self.lookup = {c["chunk_id"]: c for c in retriever.chunks}

    def retrieve(self, question: str, k: int | None = None):
        return self.retriever.search(question, k=k or self.k, mode=self.mode, alpha=self.alpha)

    def answer(self, question: str, use_adapter: bool = True, k: int | None = None, verify: bool = True) -> dict:
        ret = self.retrieve(question, k)
        hits = ret["hits"]
        result = {"question": question, "retrieved": hits, "max_dense": ret["max_dense"],
                  "companies": ret["companies"], "use_adapter": use_adapter}

        # Guardrail 1: similarity-score threshold fallback.
        if not hits or ret["max_dense"] < self.threshold:
            result.update(raw_output=None, parsed=copy.deepcopy(REFUSAL), json_ok=True, schema_errors=[],
                          verdict="Insufficient evidence", refused_by="threshold", cited=[],
                          hallucinated_citations=[], verification=None, latency_s=0.0)
            return result

        gen = self.llm.chat(build_messages(question, hits), use_adapter=use_adapter)
        obj, strict = extract_json(gen["text"])
        errs = schema_errors(obj)
        retrieved_ids = {h["chunk_id"] for h in hits}
        cites = cited_ids(obj)
        # Guardrail 2: a citation must point to a clause that was actually in the context.
        bad = [c for c in cites if c not in retrieved_ids]
        result.update(raw_output=gen["text"], parsed=obj, json_ok=strict and not errs, schema_errors=errs,
                      verdict=normalise_verdict(obj.get("verdict")) if obj else "Invalid",
                      refused_by=None, cited=[c for c in cites if c in retrieved_ids],
                      hallucinated_citations=bad, latency_s=gen["latency_s"])
        if verify and obj:
            enc = getattr(self.retriever, "encoder", None)
            result["verification"] = verify_answer(obj, self.lookup, encoder=enc)
        else:
            result["verification"] = None
        return result
