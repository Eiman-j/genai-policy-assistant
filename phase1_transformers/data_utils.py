"""
Builds the three Phase-1 toy datasets from the scraped policy snapshot.

1. Intent classification  (encoder-only):  clause -> Refund | Privacy | Warranty | Liability
2. Clause language model  (decoder-only):  stream of policy sentences for next-token prediction
3. Clause simplification  (encoder-decoder): dense legal clause -> plain-English rewrite

Labels for (1) are weak labels from section headings, keywords and the document's
policy type (described in the README).  Pairs for (3) come from two sources:
  a) template pairs: a legal-style template and a hand-written plain version with the
     same slots (company, item, number of days, ...);
  b) real corpus sentences rewritten by a rule-based legalese -> plain-English mapper
     (only sentences where at least two rules fire, so the target actually differs).
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

LABELS = ["Refund", "Privacy", "Warranty", "Liability"]

KEYWORDS = {
    "Refund": r"refund|return(s|ed|ing)?\b|cancel|money back|reimburs|exchange|chargeback|store credit|restocking",
    "Privacy": r"personal (data|information)|privacy|cookie|collect|process(ing)? (of )?(your )?data|gdpr|ccpa|"
               r"retain|retention|third[- ]part(y|ies) (share|partner)|opt[- ]out|data subject|advertis",
    "Warranty": r"warrant(y|ies)|guarantee|defect|repair|replace(ment)?|manufactur|workmanship|service provider",
    "Liability": r"liab(le|ility)|indemn|damages|disclaim|as is|consequential|limitation of|arbitration|"
                 r"hold harmless|negligence",
}
TYPE_PRIOR = {"refund": "Refund", "privacy": "Privacy", "warranty": "Warranty"}


def load_sections(snapshot_path: str | Path):
    with open(snapshot_path, encoding="utf-8") as f:
        snap = json.load(f)
    for doc in snap["documents"]:
        for sec in doc["sections"]:
            yield doc, sec


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z(\"'])|\n+", text)
    return [p.strip() for p in parts if len(p.split()) >= 5]


def label_section(doc: dict, sec: dict) -> str | None:
    """Weak label = argmax of (3 x heading keyword hits + text keyword hits + type prior)."""
    head, text = sec["heading"].lower(), sec["text"].lower()
    scores = {}
    for lab, pat in KEYWORDS.items():
        scores[lab] = 3 * len(re.findall(pat, head)) + len(re.findall(pat, text))
    prior = TYPE_PRIOR.get(doc["policy_type"])
    if prior:
        scores[prior] += 3
    best = max(scores, key=scores.get)
    second = sorted(scores.values())[-2]
    if scores[best] < 3 or scores[best] - second < 2:   # ambiguous / off-topic section
        return None
    return best


def build_intent_dataset(snapshot_path, window: int = 2, seed: int = 0, max_per_class: int = 1500):
    """Returns list of (text, label_id). Each example = `window` consecutive sentences."""
    rng = random.Random(seed)
    per_class: dict[str, list[str]] = {lab: [] for lab in LABELS}
    for doc, sec in load_sections(snapshot_path):
        lab = label_section(doc, sec)
        if lab is None:
            continue
        sents = split_sentences(sec["text"])
        for i in range(0, len(sents), window):
            chunk = " ".join(sents[i: i + window])
            if len(chunk.split()) >= 8:
                per_class[lab].append(chunk)
    data = []
    for lab, texts in per_class.items():
        rng.shuffle(texts)
        data += [(t, LABELS.index(lab)) for t in texts[:max_per_class]]
    rng.shuffle(data)
    return data


def build_lm_corpus(snapshot_path) -> list[str]:
    """All clause sentences, in document order (FAQ / policy clauses)."""
    return [s for _, sec in load_sections(snapshot_path) for s in split_sentences(sec["text"])]


# ---------------------------------------------------------------------------
# Simplification data
# ---------------------------------------------------------------------------
LEGALESE = [  # (pattern, plain replacement) - applied in order, case-insensitive
    (r"\bin the event (that|of)\b", "if"),
    (r"\bprovided,? however,? that\b", "but only if"),
    (r"\bprovided that\b", "as long as"),
    (r"\bnotwithstanding( anything to the contrary( herein)?)?\b", "despite this"),
    (r"\bpursuant to\b", "under"),
    (r"\bin accordance with\b", "under"),
    (r"\bprior to\b", "before"),
    (r"\bsubsequent to\b", "after"),
    (r"\bin lieu of\b", "instead of"),
    (r"\bshall not\b", "will not"),
    (r"\bshall\b", "will"),
    (r"\bherein(after)?\b", ""),
    (r"\bthereof\b", "of it"),
    (r"\bhereunder\b", "under these terms"),
    (r"\bwith respect to\b", "about"),
    (r"\bin connection with\b", "related to"),
    (r"\bfor the purpose of\b", "to"),
    (r"\bat (its|our) sole discretion\b", "if we choose"),
    (r"\bto the (maximum|fullest) extent permitted by (applicable )?law\b", "as far as the law allows"),
    (r"\bcommence\b", "start"),
    (r"\bterminate\b", "end"),
    (r"\btermination\b", "ending"),
    (r"\butilize\b", "use"),
    (r"\bremit\b", "pay"),
    (r"\bdeemed\b", "treated as"),
    (r"\bsuch\b", "this"),
    (r"\bin no event\b", "never"),
    (r"\bincluding,? (but|without) (not )?limit(ed|ation)( to)?\b", "including"),
    (r"\s{2,}", " "),
]


def rule_simplify(sentence: str) -> tuple[str, int]:
    out, fired = sentence, 0
    for pat, rep in LEGALESE[:-1]:
        out, n = re.subn(pat, rep, out, flags=re.I)
        fired += n
    out = re.sub(LEGALESE[-1][0], " ", out).strip()
    out = re.sub(r"\s+([,.;])", r"\1", out)
    return (out[:1].upper() + out[1:]) if out else out, fired


COMPANIES = ["the Company", "the Seller", "the Provider", "the Service", "the Store", "the Retailer"]
ITEMS = ["product", "item", "device", "subscription", "game", "order", "software license",
         "gift card", "digital content", "accessory", "membership", "furniture item"]
DAYS = ["7", "14", "15", "30", "45", "60", "90", "365"]
DATA = ["personal data", "personal information", "account data", "usage data", "payment information",
        "location data", "contact details", "device identifiers"]
PARTIES = ["third parties", "service providers", "advertising partners", "affiliates", "law enforcement"]

# (legal template, plain template)
TEMPLATES = [
    ("In the event that the Customer wishes to return the {item}, the Customer shall notify {co} within {d} days of delivery.",
     "If you want to return the {item}, tell {co_s} within {d} days of delivery."),
    ("Refunds shall be issued to the original method of payment within {d} days following receipt of the returned {item}.",
     "You get your refund on your original payment method within {d} days after the {item} arrives back."),
    ("{Co} shall not be liable for any indirect, incidental or consequential damages arising out of the use of the {item}.",
     "{Co_s} is not responsible for indirect damage caused by using the {item}."),
    ("The {item} is warranted against defects in materials and workmanship for a period of {d} days from the date of original purchase.",
     "The {item} is covered for manufacturing defects for {d} days after you buy it."),
    ("This warranty shall not apply to damage resulting from accident, misuse or unauthorized modification of the {item}.",
     "The warranty does not cover damage from accidents, misuse or changes you make to the {item}."),
    ("{Co} may collect and process the User's {data} for the purpose of providing and improving the Service.",
     "{Co_s} can collect your {data} to run and improve the service."),
    ("{Co} shall not sell the User's {data} to {party} without the User's prior express consent.",
     "{Co_s} will not sell your {data} to {party} unless you agree first."),
    ("The User may request the deletion of {data} at any time by contacting {co}, subject to applicable legal retention obligations.",
     "You can ask {co_s} to delete your {data} at any time, unless the law requires it to be kept."),
    ("Subscription fees are non-refundable except as expressly provided herein or as required by applicable law.",
     "You can't get your subscription fee back, except where these terms or the law say so."),
    ("The Customer may cancel the {item} at any time prior to the commencement of the next billing period.",
     "You can cancel the {item} any time before the next billing period starts."),
    ("Items returned more than {d} days after delivery shall not be eligible for a refund.",
     "Items returned after {d} days will not be refunded."),
    ("{Co} reserves the right to modify or terminate the Service at its sole discretion without prior notice.",
     "{Co_s} can change or stop the service whenever it wants, without telling you first."),
    ("Notwithstanding the foregoing, {Co_l} total liability shall in no event exceed the amount paid by the Customer in the preceding {d} days.",
     "In any case, {co_s} will never owe you more than what you paid in the last {d} days."),
    ("A restocking fee may be deducted from the refund in the event that the {item} is returned opened or incomplete.",
     "If the {item} comes back opened or incomplete, a restocking fee may be taken from your refund."),
    ("{Co} may disclose {data} to {party} where required pursuant to a valid legal request.",
     "{Co_s} may share {data} with {party} when the law requires it."),
    ("The User shall indemnify and hold harmless {co} from any claims arising from the User's breach of these Terms.",
     "You will cover {co_s}'s costs if someone makes a claim because you broke these terms."),
    ("Any dispute arising hereunder shall be resolved by binding arbitration rather than in court.",
     "Disputes under these terms go to binding arbitration, not to court."),
    ("{Data_c} shall be retained only for as long as is necessary to fulfil the purposes for which it was collected.",
     "{Data_c} is kept only as long as it is needed."),
    ("The {item} must be returned in its original packaging, together with all accessories and proof of purchase.",
     "Return the {item} in its original box, with all parts and your receipt."),
    ("Digital content shall not be eligible for a refund once the download or streaming thereof has commenced.",
     "You can't get a refund for digital content once you start downloading or streaming it."),
]


def build_simplification_pairs(snapshot_path=None, n_template: int = 4000, seed: int = 0):
    rng = random.Random(seed)
    pairs = []
    for _ in range(n_template):
        legal, plain = rng.choice(TEMPLATES)
        co = rng.choice(COMPANIES)                       # e.g. "the Seller"
        cap = lambda s: s[:1].upper() + s[1:]            # noqa: E731
        data = rng.choice(DATA)
        slots = dict(item=rng.choice(ITEMS), d=rng.choice(DAYS), data=data, party=rng.choice(PARTIES),
                     co=co, Co=cap(co), Co_l=cap(co) + "'s", co_s=co.lower(), Co_s=cap(co.lower()),
                     Data_c=cap(data))
        pairs.append((legal.format(**slots), plain.format(**slots)))
    if snapshot_path is not None:
        for sent in build_lm_corpus(snapshot_path):
            if 8 <= len(sent.split()) <= 45:
                simple, fired = rule_simplify(sent)
                if fired >= 2:
                    pairs.append((sent, simple))
    rng.shuffle(pairs)
    return pairs


def split(data, val_frac=0.1, test_frac=0.1, seed=0):
    rng = random.Random(seed)
    data = list(data)
    rng.shuffle(data)
    n = len(data)
    n_val, n_test = int(n * val_frac), int(n * test_frac)
    return data[n_val + n_test:], data[:n_val], data[n_val: n_val + n_test]
