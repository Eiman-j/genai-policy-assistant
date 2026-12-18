"""
Builds the Phase-3 instruction dataset:  (question + retrieved-style context) -> cited JSON answer.

Pipeline (fully reproducible, no external LLM needed):
 1. Chunk the snapshot exactly like Phase 2.
 2. Drop every chunk from a section that contains a benchmark gold clause (no test leakage).
 3. In each remaining chunk find "rule sentences" - sentences with a permission / obligation /
    prohibition pattern ("you may ...", "you cannot ...", "we will not ...", "... non-refundable").
 4. Turn the rule into a question that names the company ("Under Steam's refund policy, can I ...?"),
    derive the verdict from negation / condition cues, extract the conditions, and write a short
    answer that cites the clause id and quotes it word-for-word.
 5. Wrap the gold clause with 2-4 distractor clauses (same document, same policy type from other
    companies, random) in random order - this mimics real top-k retrieval and teaches the model to
    cite the RIGHT clause.
 6. Add refusal examples: the same questions with contexts from OTHER companies only, and
    off-topic questions, both labelled "Insufficient evidence".

Output: phase3_peft/data/sft_train.jsonl, sft_val.jsonl  (chat "messages" format) and
        sft_val_review.csv - the validation split for MANUAL verification (see README).

NOTE: the committed sft_val.jsonl has been checked and corrected by hand (log in sft_val_review.csv).
Re-running this script overwrites those fixes; only do so if you intend to redo the manual review.

Usage: python -m phase3_peft.build_sft_dataset --snapshot data/snapshot/policies_snapshot.json
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

from phase2_rag.benchmark import load_benchmark, resolve_gold
from phase2_rag.chunking import build_chunks
from phase2_rag.prompts import REFUSAL, build_messages, to_target

NEG = re.compile(r"\b(not|no|never|cannot|can't|won't|don't|doesn't|non-refundable|nonrefundable|ineligible|"
                 r"excluded|prohibited)\b", re.I)
COND = re.compile(r"\b(if|unless|within|provided|except|only|subject to|as long as|until|after|before|"
                  r"in which case|so long as|where required|upon|at least)\b", re.I)
COND_PHRASE = re.compile(r"\b(if|unless|within|provided that|except|only if|only|subject to|as long as|until|"
                         r"after|before|so long as|at least)\b([^,.;:]{3,90})", re.I)

# (regex on a sentence, question template, verdict hint)
PATTERNS = [
    (re.compile(r"\byou (?:may not|cannot|can't|must not|are not (?:allowed|permitted) to) ([^,.;:]{8,140})", re.I),
     "can I {x}?", "No"),
    (re.compile(r"\byou (?:may|can|are (?:able|allowed|entitled|permitted) to|have the right to) ([^,.;:]{8,140})", re.I),
     "can I {x}?", None),
    (re.compile(r"\byou (?:must|need to|are required to|have to) ([^,.;:]{8,140})", re.I),
     "do I have to {x}?", None),
    (re.compile(r"\bwe (?:do not|don't|will not|won't|never) ([^,.;:]{8,140})", re.I),
     "does {co} {x}?", "No"),
    (re.compile(r"\byou (?:will not|won't|are not|shall not) be (?:entitled|eligible) (?:to|for) ([^,.;:]{4,120})", re.I),
     "am I entitled to {x}?", "No"),
    # "<subject> is/are not covered/available/refundable ..." -> "Is/are <subject> covered ...?"
    (re.compile(r"^(?:the |any |all )?([A-Za-z][^,.;:]{3,80}?) (is|are) not (covered|available|refundable|eligible|permitted|"
                r"allowed|transferable)([^.;:]{0,80})", re.I),
     "{v} {x}?", "No"),
    (re.compile(r"\b(?:this|the) (?:warranty|policy|agreement|terms?) does not apply to ([^,.;:]{6,120})", re.I),
     "does the {ptype} apply to {x}?", "No"),
    (re.compile(r"\bwe (?:may|can|might) ([^,.;:]{8,140})", re.I),
     "can {co} {x}?", None),
    (re.compile(r"\bwe will ([^,.;:]{8,140})", re.I),
     "will {co} {x}?", None),
    (re.compile(r"\bwe (collect|share|use|retain|keep|sell|process|store|disclose|offer|provide|refund|charge|"
                r"transfer|delete) ([^,.;:]{5,140})", re.I),
     "does {co} {v} {x}?", None),
]

PRONOUNS = [(r"\byour\b", "my"), (r"\byours\b", "mine"), (r"\byourself\b", "myself"),
            # object position ("contact you", "to you") -> "me"; subject position ("you provide") -> "I"
            (r"\b(to|with|for|from|by|of|about|notify|contact|charge|send|give|let|allow|ask|tell|email|help) you\b", r"\1 me"),
            (r"\byou\b", "I"),
            (r"\bour\b", "{co}'s"), (r"\bus\b", "{co}"), (r"\bwe\b", "{co}")]

LEADS = [
    "Under {co}'s {title}, {q}", "According to {co}'s {title}, {q}", "{Q} ({co})", "With {co}, {q}",
    "{co} {ptype}: {q}",
]
PTYPE = {"refund": "refund policy", "warranty": "warranty", "privacy": "privacy policy", "tos": "terms"}

OFF_TOPIC = [
    "What is the capital of Australia?", "Write me a poem about the ocean.", "How do I bake sourdough bread?",
    "Who won the 2018 football World Cup?", "What's the best laptop for gaming under $1000?",
    "Explain quantum entanglement simply.", "Translate 'good morning' into French.",
    "What is 17 times 23?", "Recommend a good movie for tonight.", "How do I fix a flat bicycle tyre?",
    "What are the symptoms of the flu?", "Can you give me investment advice on Tesla stock?",
    "How tall is Mount Everest?", "What is the population of Pakistan?", "Write a Python function to sort a list.",
    "What's the weather like in Islamabad today?", "Who painted the Mona Lisa?",
    "Is it legal to drive without a licence in Germany?", "How many calories are in a banana?",
    "What is the meaning of life?",
]

SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\"'])")


def swap_pronouns(x: str, co: str) -> str:
    for pat, rep in PRONOUNS:
        x = re.sub(pat, rep.replace("{co}", co), x, flags=re.I)
    return x.strip()


def conditions_of(sentence: str) -> list[str]:
    out = []
    for m in COND_PHRASE.finditer(sentence):
        phrase = (m.group(1) + m.group(2)).strip()
        if len(phrase.split()) >= 3 and phrase.lower() not in (o.lower() for o in out):
            out.append(phrase)
    return out[:2]


def quote_of(sentence: str, max_words: int = 30) -> str:
    words = sentence.split()
    return " ".join(words[:max_words])


def make_example(chunk: dict, rng: random.Random):
    """Return (question, gold_answer_dict) or None for one rule sentence of the chunk."""
    sents = [s.strip() for s in SENT_SPLIT.split(chunk["text"]) if 8 <= len(s.split()) <= 60]
    rng.shuffle(sents)
    co = chunk["company"]
    ordered = [(s, p) for p in PATTERNS if p[2] == "No" for s in sents] + \
              [(s, p) for p in PATTERNS if p[2] != "No" for s in sents]
    for s, (pat, qtpl, hint) in ordered:
        m = pat.search(s)
        if not m:
            continue
        if len(m.groups()) == 4:   # "<subject> is not covered by ..." form
            v, x = m.group(2).lower(), f"{m.group(1)} {m.group(3).lower()}{m.group(4)}"
        elif len(m.groups()) == 2:
            v, x = m.group(1).lower(), m.group(2)
        else:
            v, x = "", m.group(1)
        x = re.split(r"\b(?:unless|if|except|provided|within|until|so long as|as long as)\b", x, flags=re.I)[0]
        x = swap_pronouns(x, co).rstrip(" ,;:")
        caps = sum(w.isupper() and len(w) > 1 for w in x.split()) / max(1, len(x.split()))
        if (not (3 <= len(x.split()) <= 26) or re.search(r"[\[\]{}<>|()]", x) or caps > 0.3
                or re.search(r"\b(it|them|this|that|these|those|such)$", x, re.I)):  # dangling reference
            continue
        core = qtpl.format(x=x, co=co, v=v, ptype=PTYPE[chunk["policy_type"]])
        # don't name the company twice ("With Spotify, does Spotify ...")
        lead = rng.choice(LEADS if co not in core else ["Under the {ptype}, {q}", "{Q}"])
        q = lead.format(co=co, title=PTYPE[chunk["policy_type"]], ptype=PTYPE[chunk["policy_type"]],
                        q=core, Q=core[:1].upper() + core[1:])
        q = q[:1].upper() + q[1:]
        # ---- verdict
        rest = s[m.end():] + " " + s[: m.start()]
        conds = conditions_of(s)
        if hint == "No":                    # prohibition pattern ("you may not", "we do not", ...)
            verdict = "No"
        elif conds or COND.search(rest):
            verdict = "Conditional"
        else:
            verdict = "Yes"
        lead_txt = {"Yes": "Yes.", "No": "No.", "Conditional": "Yes, but only under certain conditions."}[verdict]
        cid = chunk["chunk_id"]
        answer = f"{lead_txt} According to the {chunk['title']}, \"{quote_of(s, 40)}\" [{cid}]."
        if verdict == "Conditional" and conds:
            answer += f" This applies {conds[0]} [{cid}]."
        gold = {"verdict": verdict, "answer": answer, "conditions": conds if verdict != "No" else conds[:1],
                "citations": [{"chunk_id": cid, "quote": quote_of(s)}]}
        return q, gold
    return None


def pick_distractors(gold: dict, chunks: list[dict], rng: random.Random, n: int, exclude_company: bool = False):
    same_doc = [c for c in chunks if c["doc_id"] == gold["doc_id"] and c["chunk_id"] != gold["chunk_id"]]
    same_type = [c for c in chunks if c["policy_type"] == gold["policy_type"] and c["company"] != gold["company"]]
    pool_any = [c for c in chunks if c["company"] != gold["company"]] if exclude_company else chunks
    picks = []
    if not exclude_company and same_doc:
        picks.append(rng.choice(same_doc))
    if same_type:
        picks.append(rng.choice(same_type))
    while len(picks) < n:
        c = rng.choice(pool_any)
        if c["chunk_id"] != gold["chunk_id"] and c not in picks:
            picks.append(c)
    return picks[:n]


def build(snapshot, benchmark=None, n_target=640, refusal_frac=0.15, val_size=60, seed=13,
          max_words=180, overlap=40):
    rng = random.Random(seed)
    chunks = build_chunks(snapshot, max_words, overlap)
    banned_sections = set()
    if benchmark and Path(benchmark).exists():
        items = resolve_gold(load_benchmark(benchmark), chunks)
        lookup = {c["chunk_id"]: c for c in chunks}
        for it in items:
            for cid in it["gold_chunks"]:
                banned_sections.add((lookup[cid]["doc_id"], lookup[cid]["section_id"]))
    usable = [c for c in chunks if (c["doc_id"], c["section_id"]) not in banned_sections]
    print(f"{len(chunks)} chunks, {len(usable)} usable after removing benchmark sections")

    answerable = []
    order = usable[:]
    rng.shuffle(order)
    for c in order:
        ex = make_example(c, rng)
        if ex:
            answerable.append((c, *ex))
    n_ans = min(len(answerable), int(n_target * (1 - refusal_frac)))
    # Rule sentences are mostly permissions ("you may ..."); cap "Yes" so the model doesn't learn a Yes-bias.
    yes = [a for a in answerable if a[2]["verdict"] == "Yes"]
    other = [a for a in answerable if a[2]["verdict"] != "Yes"]
    n_yes = min(len(yes), int(0.8 * len(other)))          # Yes <= ~45% of answerable examples
    answerable = other[: n_ans - n_yes] + yes[:n_yes]
    rng.shuffle(answerable)

    examples = []
    for c, q, gold in answerable:
        ctx = pick_distractors(c, usable, rng, rng.randint(2, 4)) + [c]
        rng.shuffle(ctx)
        examples.append({"messages": build_messages(q, ctx) + [{"role": "assistant", "content": to_target(gold)}],
                         "meta": {"kind": "answerable", "verdict": gold["verdict"], "gold_chunk": c["chunk_id"],
                                  "question": q}})
    n_ref = int(n_target * refusal_frac)
    for i in range(n_ref):
        if i % 3 == 2:  # off-topic question with random policy context
            q = rng.choice(OFF_TOPIC)
            ctx = rng.sample(usable, rng.randint(3, 5))
            kind = "refusal_offtopic"
        else:           # wrong-company context: the answer is NOT in these clauses
            c, q, _ = rng.choice(answerable)
            ctx = pick_distractors(c, usable, rng, rng.randint(3, 5), exclude_company=True)
            kind = "refusal_wrong_company"
        examples.append({"messages": build_messages(q, ctx) + [{"role": "assistant", "content": to_target(REFUSAL)}],
                         "meta": {"kind": kind, "verdict": "Insufficient evidence", "gold_chunk": None,
                                  "question": q}})
    rng.shuffle(examples)
    return examples[val_size:], examples[:val_size]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="data/snapshot/policies_snapshot.json")
    ap.add_argument("--benchmark", default="phase2_rag/benchmark.json")
    ap.add_argument("--out_dir", default="phase3_peft/data")
    ap.add_argument("--n", type=int, default=640)
    args = ap.parse_args()
    train, val = build(args.snapshot, args.benchmark, n_target=args.n)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sft_train.jsonl", train), ("sft_val.jsonl", val)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "sft_val_review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "kind", "question", "target_json", "verified_ok (fill in)", "notes"])
        for i, r in enumerate(val):
            w.writerow([i, r["meta"]["kind"], r["meta"]["question"], r["messages"][-1]["content"], "", ""])
    from collections import Counter
    print("train:", len(train), Counter(r["meta"]["verdict"] for r in train))
    print("val:  ", len(val), Counter(r["meta"]["verdict"] for r in val))


if __name__ == "__main__":
    main()
