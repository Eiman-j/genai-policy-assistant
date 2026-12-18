"""
Gradio front-end for the Policy Compliance Assistant ("ClauseCheck").

Two tabs:
  Ask    - question box, example chips, verdict card with cited answer, the source clauses
           (with the company's logo) and a Base / LoRA toggle for the live comparison
  About  - what the project does: pipeline, the three phases, the indexed documents and,
           if notebook 06 has been run, the Base-vs-LoRA results table

Run from Colab (07_gradio_app.ipynb) or locally:
    python -m app.app --index artifacts/index --adapter artifacts/qlora_adapter
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
from collections import defaultdict

import gradio as gr

GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6

# ---------------------------------------------------------------------------- brand data
# Logos load in the *viewer's* browser from the Simple Icons CDN; if one can't load, a coloured
# monogram is shown instead (Microsoft has no Simple Icons entry, so it always uses the monogram).
COMPANY_META = {
    "Apple": ("apple", "000000"), "Netflix": ("netflix", "E50914"), "Spotify": ("spotify", "1DB954"),
    "Google": ("google", "4285F4"), "Microsoft": (None, "00A4EF"), "GitHub": ("github", "181717"),
    "Discord": ("discord", "5865F2"), "Reddit": ("reddit", "FF4500"), "Shopify": ("shopify", "7AB55C"),
    "Steam": ("steam", "000000"), "Dropbox": ("dropbox", "0061FF"), "Mozilla": ("mozilla", "000000"),
    "Etsy": ("etsy", "F16521"), "Adobe": (None, "FF0000"), "IKEA": ("ikea", "0058A3"),
    "Epic Games": ("epicgames", "313131"), "Patagonia": (None, "1A1A1A"),
}
TYPE_LABEL = {"tos": "Terms", "privacy": "Privacy", "refund": "Refunds", "warranty": "Warranty"}

VERDICT = {  # label, text colour, background
    "Yes": ("Eligible", "#0b6b3a", "#dff3e7"),
    "No": ("Not eligible", "#a5281b", "#fbe3df"),
    "Conditional": ("Conditional", "#8a5300", "#fdefd2"),
    "Insufficient evidence": ("Not enough evidence", "#4a4f57", "#eceae6"),
    "Invalid": ("Couldn't read the answer", "#4a4f57", "#eceae6"),
}
VERDICT_ICON = {"Yes": "✓", "No": "✕", "Conditional": "◐", "Insufficient evidence": "?", "Invalid": "!"}

EXAMPLES = [
    "Can I get a refund for the unused part of my Netflix subscription?",
    "Does Apple's warranty cover water damage?",
    "Can a 14-year-old use Spotify?",
    "Does Discord sell my personal information?",
    "Can I opt out of Netflix's arbitration agreement?",
    "What is Steam's refund window?",
]

# Gradio follows the viewer's OS dark mode by adding a "dark" class, which turns text white on our cream
# background. This script keeps the app in light mode.
FORCE_LIGHT_JS = """
() => {
  const strip = () => document.querySelectorAll('.dark').forEach(el => el.classList.remove('dark'));
  strip();
  new MutationObserver(strip).observe(document.documentElement, {attributes: true, subtree: true, attributeFilter: ['class']});
}
"""

CSS = """
:root, .dark { --cream:#f7f1e8; --cream-2:#efe6d8; --ink:#1d1b18; --muted:#6b645a; --line:#e4d9c8;
  --blue:#1f6bff; --blue-d:#1556d6; --card:#fffdf9; }
html, body, gradio-app, .gradio-container, .main, .wrap, .contain { background: var(--cream) !important; }
body, .gradio-container, .gradio-container * { color-scheme: light; }
.gradio-container { --body-text-color: #1d1b18; --body-text-color-subdued: #6b645a; --block-label-text-color: #6b645a;
  --block-title-text-color: #1d1b18; --input-background-fill: #fffdf9; --block-background-fill: #fffdf9;
  --background-fill-primary: #fffdf9; --background-fill-secondary: #f7f1e8; --border-color-primary: #e4d9c8; }
body, .prose, .gradio-container p, .gradio-container li, .gradio-container td, .gradio-container h1,
.gradio-container h2, .gradio-container h3, .gradio-container h4 { color: var(--ink); }
.gradio-container { max-width: 1040px !important; margin: 0 auto !important; padding: 0 20px 40px !important;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif !important; }
footer { display: none !important; }

/* top bar */
#topbar { display:flex; align-items:center; justify-content:space-between; padding:18px 4px 6px; }
#topbar .brand { display:flex; align-items:center; gap:10px; font-weight:700; font-size:1.15rem; letter-spacing:-.01em; }
#topbar .mark { width:30px; height:30px; border-radius:9px; background:var(--ink); color:var(--cream);
  display:grid; place-items:center; font-size:.95rem; }
#topbar .tag { font-size:.8rem; color:var(--muted); border:1px solid var(--line); border-radius:999px; padding:5px 12px; background:var(--card); }

/* tabs styled as pills */
.tabs { background: transparent !important; border: none !important; }
.tab-wrapper, .tab-container { justify-content:center !important; border:none !important; }
.tab-container button, button[role="tab"] { border-radius:999px !important; padding:6px 18px !important;
  border:1px solid transparent !important; color:var(--muted) !important; font-weight:500 !important; background:transparent !important; }
.tab-container button.selected, button[role="tab"][aria-selected="true"] { background:var(--card) !important;
  border-color:var(--line) !important; color:var(--ink) !important; box-shadow:0 1px 2px rgba(0,0,0,.04); }
.tab-container button.selected::after { display:none !important; }

/* hero */
#hero { text-align:center; padding:42px 0 10px; }
#hero h1 { font-size:clamp(2rem, 4.6vw, 3.2rem); line-height:1.05; letter-spacing:-.035em; font-weight:700; margin:0; color:var(--ink); }
#hero p { color:var(--muted); font-size:1.02rem; margin:14px auto 0; max-width:560px; }

/* search pill */
#ask-row { max-width:680px; margin:22px auto 6px !important; background:var(--card); border:1px solid var(--line);
  border-radius:999px; padding:6px 6px 6px 18px !important; box-shadow:0 6px 24px rgba(60,40,10,.06); gap:8px !important;
  align-items:center !important; flex-wrap:nowrap !important; }
#ask-row .block, #ask-row .form { border:none !important; box-shadow:none !important; background:transparent !important; padding:0 !important; }
#ask-box textarea { border:none !important; box-shadow:none !important; background:transparent !important; font-size:1rem !important;
  padding:10px 0 !important; resize:none !important; color:var(--ink) !important; }
#ask-btn { background:var(--blue) !important; color:#fff !important; border:none !important; border-radius:999px !important;
  min-width:96px !important; max-width:120px !important; font-weight:600 !important; height:44px; }
#ask-btn:hover { background:var(--blue-d) !important; }

/* example chips */
#chips { justify-content:center !important; gap:8px !important; flex-wrap:wrap !important; max-width:820px; margin:10px auto 0 !important; }
#chips button { flex:0 0 auto !important; width:auto !important; min-width:0 !important; border-radius:999px !important;
  background:var(--card) !important; border:1px solid var(--line) !important; color:var(--ink) !important;
  font-weight:450 !important; font-size:.83rem !important; padding:6px 14px !important; box-shadow:none !important; }
#chips button:hover { border-color:#cbbba3 !important; background:#fff !important; }

/* settings: one plain box, plain labels, no pills */
#settings { max-width:680px; margin:18px auto 0 !important; background:#fff !important; border:1px solid var(--line) !important;
  border-radius:12px !important; padding:14px 18px !important; gap:28px !important; align-items:flex-start !important;
  box-shadow:none !important; flex-wrap:nowrap !important; }
#settings > *, #settings .block, #settings .form, #settings fieldset, #settings .wrap, #settings .container {
  background:transparent !important; border:none !important; box-shadow:none !important; padding:0 !important; }
#settings [data-testid="block-info"], #settings .block-title, #settings .block-info, #settings .block-label {
  display:block !important; background:none !important; border:none !important; box-shadow:none !important; padding:0 !important;
  margin:0 0 8px !important; color:var(--ink) !important; font-size:.85rem !important; font-weight:600 !important;
  text-transform:none !important; letter-spacing:0 !important; }
#settings .wrap label { background:none !important; border:none !important; box-shadow:none !important; padding:0 16px 0 0 !important;
  color:var(--ink) !important; font-weight:400 !important; }
#settings .wrap label.selected { background:none !important; color:var(--ink) !important; }
#settings input[type=radio] { accent-color:var(--blue); border:1.5px solid #b8ad9c !important; background-color:#fff !important; }
#settings input[type=radio]:checked { background-color:var(--blue) !important; border-color:var(--blue) !important; }
#settings input[type=range] { accent-color:var(--blue); }
#settings input[type=number] { background:#fff !important; color:var(--ink) !important; border:1px solid var(--line) !important;
  border-radius:6px !important; width:52px !important; box-shadow:none !important; }
#settings button.reset-button, #settings button[aria-label*="eset"] { display:none !important; }
#settings .min_value, #settings .max_value { color:var(--muted) !important; }

/* answer card */
.cc-card { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:22px 24px; margin-top:18px;
  box-shadow:0 10px 30px rgba(60,40,10,.06); }
.cc-head { display:flex; align-items:center; gap:12px; flex-wrap:wrap; }
.cc-badge { display:inline-flex; align-items:center; gap:8px; padding:7px 14px; border-radius:999px; font-weight:650; font-size:.95rem; }
.cc-badge i { font-style:normal; width:20px; height:20px; border-radius:50%; display:grid; place-items:center; font-size:.75rem;
  background:rgba(255,255,255,.7); }
.cc-q { color:var(--muted); font-size:.92rem; }
.cc-answer { font-size:1.04rem; line-height:1.6; margin:14px 0 4px; color:var(--ink); }
.cc-cite { display:inline-block; font-size:.72rem; font-family:ui-monospace, SFMono-Regular, Menlo, monospace; background:#eef3ff;
  color:var(--blue-d); border-radius:6px; padding:1px 6px; margin:0 2px; vertical-align:1px; }
.cc-conds { margin:12px 0 0; padding:12px 16px; background:#fbf6ee; border-radius:12px; border:1px dashed var(--line); }
.cc-conds b { font-size:.8rem; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }
.cc-conds ul { margin:6px 0 0; padding-left:18px; }
.cc-meta { display:flex; gap:14px; flex-wrap:wrap; margin-top:14px; color:var(--muted); font-size:.8rem; }
.cc-meta span { display:inline-flex; align-items:center; gap:6px; }
.cc-warn { color:#a5281b; }
.cc-empty { text-align:center; color:var(--muted); padding:8px 0 0; font-size:.9rem; }

/* clause cards */
.cc-clauses { display:grid; gap:10px; margin-top:4px; }
.cc-clause { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px 16px; }
.cc-clause.cited { border-color:#b9cdfd; box-shadow:inset 3px 0 0 var(--blue); }
.cc-clause .top { display:flex; align-items:center; gap:10px; margin-bottom:6px; }
.cc-clause .title { font-weight:600; font-size:.9rem; }
.cc-clause .sec { color:var(--muted); font-size:.82rem; }
.cc-clause .right { margin-left:auto; display:flex; gap:6px; align-items:center; }
.cc-pill { font-size:.72rem; border-radius:999px; padding:2px 8px; background:var(--cream-2); color:var(--muted); }
.cc-pill.blue { background:#e6eeff; color:var(--blue-d); }
.cc-clause .body { font-size:.88rem; line-height:1.55; color:#38342e; }
.cc-clause a { color:var(--blue-d); font-size:.8rem; text-decoration:none; }

/* logos */
.logo { position:relative; display:inline-grid; place-items:center; width:var(--s,28px); height:var(--s,28px); flex:0 0 auto;
  border-radius:8px; background:#fff; border:1px solid var(--line); overflow:hidden; }
.logo b { color:#fff; background:var(--c); width:100%; height:100%; display:grid; place-items:center; font-size:calc(var(--s,28px)*.45); }
.logo img { position:absolute; inset:18%; width:64%; height:64%; background:#fff; }

/* sources strip */
#sources { text-align:center; margin:38px 0 6px; }
#sources .lbl { color:var(--muted); font-size:.82rem; margin-bottom:12px; }
#sources .row { display:flex; justify-content:center; flex-wrap:wrap; gap:18px 26px; }
#sources .item { display:flex; align-items:center; gap:8px; font-size:.86rem; color:#433e37; font-weight:500; }

/* accordions */
.cc-acc { background:transparent !important; border:none !important; margin-top:10px !important; }
.cc-acc > button, .cc-acc .label-wrap { font-weight:600 !important; color:var(--ink) !important; }

/* about page */
.ab { max-width:880px; margin:0 auto; }
.ab-hero { text-align:center; padding:34px 0 8px; }
.ab-hero h2 { font-size:2.1rem; letter-spacing:-.03em; margin:0; }
.ab-hero p { color:var(--muted); max-width:640px; margin:12px auto 0; line-height:1.6; }
.ab h3 { font-size:1.2rem; letter-spacing:-.01em; margin:34px 0 12px; }
.ab .sub { color:var(--muted); font-size:.9rem; margin:-6px 0 14px; }
.flow { display:grid; grid-template-columns:repeat(5, 1fr); gap:10px; }
.flow .st { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px; position:relative; }
.flow .st .n { width:24px; height:24px; border-radius:50%; background:var(--ink); color:var(--cream); display:grid; place-items:center;
  font-size:.75rem; font-weight:700; margin-bottom:8px; }
.flow .st b { display:block; font-size:.92rem; margin-bottom:4px; }
.flow .st span { color:var(--muted); font-size:.8rem; line-height:1.45; display:block; }
.phases { display:grid; grid-template-columns:repeat(3, 1fr); gap:12px; }
.ph { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:18px; }
.ph .k { font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; color:var(--blue-d); font-weight:700; }
.ph h4 { margin:6px 0 8px; font-size:1.02rem; }
.ph ul { margin:0; padding-left:18px; color:#433e37; font-size:.86rem; line-height:1.6; }
.docs { display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:10px; }
.doc { display:flex; gap:12px; align-items:center; background:var(--card); border:1px solid var(--line); border-radius:14px; padding:12px 14px; }
.doc .t { font-weight:600; font-size:.88rem; line-height:1.3; }
.doc .m { color:var(--muted); font-size:.78rem; margin-top:2px; }
.doc a { color:inherit; text-decoration:none; }
table.res { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:14px; overflow:hidden; font-size:.88rem; }
table.res th, table.res td { padding:10px 14px; border:none !important; border-bottom:1px solid var(--line) !important; text-align:left; }
table.res th { background:#fbf6ee; font-weight:600; color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.05em; }
table.res td.num { text-align:right; font-variant-numeric:tabular-nums; }
table.res .up { color:#0b6b3a; font-weight:600; } table.res .down { color:#a5281b; font-weight:600; }
.note { background:#fbf6ee; border:1px dashed var(--line); border-radius:12px; padding:12px 16px; color:var(--muted); font-size:.88rem; }
.disc { text-align:center; color:var(--muted); font-size:.78rem; margin:34px 0 0; }
@media (max-width: 760px) { .flow, .phases { grid-template-columns:1fr; } }
"""


# ---------------------------------------------------------------------------- helpers
def logo(company: str, size: int = 28) -> str:
    slug, color = COMPANY_META.get(company, (None, "6b645a"))
    initial = html.escape(company[:1])
    img = (f'<img src="https://cdn.simpleicons.org/{slug}/{color}" alt="" loading="lazy" '
           f'onerror="this.remove()">') if slug else ""
    return f'<span class="logo" style="--s:{size}px;--c:#{color}" title="{html.escape(company)}"><b>{initial}</b>{img}</span>'


def _cites(text: str) -> str:
    return re.sub(r"\[([A-Za-z0-9_\-]+_c\d{3})\]", r'<span class="cc-cite">\1</span>', html.escape(text))


def render(res: dict) -> tuple[str, str, str]:
    """Returns (answer card html, clauses html, raw json)."""
    obj = res.get("parsed") or {}
    v = res.get("verdict", "Invalid")
    label, fg, bg = VERDICT.get(v, VERDICT["Invalid"])
    answer = obj.get("answer") if isinstance(obj.get("answer"), str) else (res.get("raw_output") or "")
    conds = obj.get("conditions") if isinstance(obj.get("conditions"), list) else []

    parts = [f'<div class="cc-card"><div class="cc-head">'
             f'<span class="cc-badge" style="color:{fg};background:{bg}"><i>{VERDICT_ICON.get(v, "!")}</i>{label}</span>'
             f'<span class="cc-q">{html.escape(res.get("question", ""))}</span></div>'
             f'<div class="cc-answer">{_cites(answer)}</div>']
    if conds:
        parts.append('<div class="cc-conds"><b>Conditions &amp; exceptions</b><ul>' +
                     "".join(f"<li>{html.escape(str(c))}</li>" for c in conds) + "</ul></div>")
    meta = [f'<span>{"LoRA fine-tuned" if res.get("use_adapter") else "Base model"}</span>',
            f'<span>Top match {res.get("max_dense", 0):.2f}</span>']
    if res.get("latency_s"):
        meta.append(f'<span>{res["latency_s"]:.1f}s</span>')
    ver = res.get("verification") or {}
    if ver.get("claim_support_rate") is not None:
        meta.append(f'<span>{ver["claim_support_rate"]:.0%} of claims backed by their cited clause</span>')
    if res.get("refused_by") == "threshold":
        meta.append("<span>Stopped by the relevance guardrail: no clause was similar enough</span>")
    if res.get("hallucinated_citations"):
        meta.append(f'<span class="cc-warn">Removed citations to clauses that weren\'t retrieved: '
                    f'{html.escape(", ".join(res["hallucinated_citations"]))}</span>')
    parts.append('<div class="cc-meta">' + "".join(meta) + "</div></div>")

    cited = set(res.get("cited", []))
    cards = []
    for h in res.get("retrieved", []):
        is_c = h["chunk_id"] in cited
        text = h["text"]
        sec_html = "" if h["section"] == h["title"] else f'<div class="sec">{html.escape(h["section"])}</div>'
        cited_pill = '<span class="cc-pill blue">cited</span>' if is_c else ""
        cards.append(
            f'<div class="cc-clause{" cited" if is_c else ""}"><div class="top">{logo(h["company"], 26)}'
            f'<div><div class="title">{html.escape(h["title"])}</div>{sec_html}</div>'
            f'<div class="right">{cited_pill}'
            f'<span class="cc-pill">{html.escape(h["chunk_id"])}</span></div></div>'
            f'<div class="body">{html.escape(text[:700])}{"…" if len(text) > 700 else ""}</div>'
            f'<a href="{html.escape(h["url"])}" target="_blank" rel="noopener">Open original policy ↗</a></div>')
    clauses = ('<div class="cc-clauses">' + "".join(cards) + "</div>") if cards else \
        '<div class="cc-empty">No clauses were retrieved for this question.</div>'
    raw = json.dumps(obj, indent=2, ensure_ascii=False) if obj else (res.get("raw_output") or "")
    return "".join(parts), clauses, raw


def documents(chunks: list[dict]) -> list[dict]:
    docs: dict[str, dict] = {}
    n = defaultdict(int)
    for c in chunks:
        docs.setdefault(c["doc_id"], {k: c[k] for k in ("doc_id", "company", "title", "policy_type", "url")})
        n[c["doc_id"]] += 1
    for d in docs.values():
        d["chunks"] = n[d["doc_id"]]
    return sorted(docs.values(), key=lambda d: (d["company"], d["policy_type"]))


def sources_strip(docs: list[dict]) -> str:
    comps = sorted({d["company"] for d in docs})
    items = "".join(f'<div class="item">{logo(c, 26)}{html.escape(c)}</div>' for c in comps)
    return (f'<div id="sources"><div class="lbl">Answers come only from {len(docs)} public policies by</div>'
            f'<div class="row">{items}</div></div>')


def results_table(path: str | None) -> str:
    if not path or not os.path.exists(path):
        return ('<div class="note">The Base vs fine-tuned comparison appears here after you run '
                '<b>notebook 06</b> (it saves <code>results_summary.csv</code> to your Drive artifacts folder).</div>')
    import pandas as pd

    df = pd.read_csv(path, index_col=0)
    lower_better = ("Missed-exception", "Hallucinated", "latency")
    rows = []
    for name, r in df.iterrows():
        if "latency" in name.lower():
            continue
        b, l = r.get("Base RAG"), r.get("LoRA RAG")
        d = (l - b) if pd.notna(b) and pd.notna(l) else None
        good = d is not None and ((d < 0) if any(k.lower() in name.lower() for k in lower_better) else (d > 0))
        cls = "" if d is None or abs(d) < 1e-9 else ("up" if good else "down")
        fmt = (lambda x: "–" if pd.isna(x) else f"{x:.2f}")
        rows.append(f"<tr><td>{html.escape(name)}</td><td class='num'>{fmt(b)}</td><td class='num'>{fmt(l)}</td>"
                    f"<td class='num {cls}'>{'' if d is None else f'{d:+.2f}'}</td></tr>")
    return ("<table class='res'><thead><tr><th>Metric (40 test questions)</th><th>Base</th><th>Fine-tuned</th>"
            "<th>Change</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def about_html(docs: list[dict], results_path: str | None, threshold: float) -> str:
    n_chunks = sum(d["chunks"] for d in docs)
    by_type = defaultdict(int)
    for d in docs:
        by_type[TYPE_LABEL.get(d["policy_type"], d["policy_type"])] += 1
    type_txt = ", ".join(f"{v} {k.lower()}" for k, v in sorted(by_type.items(), key=lambda x: -x[1]))
    flow = [
        ("Ask", "You ask about a refund, warranty, privacy or terms question."),
        ("Retrieve", f"BM25 keyword search + bge-small embeddings (FAISS) find the top clauses among {n_chunks:,} chunks."),
        ("Guardrail", f"If no clause is similar enough (cosine &lt; {threshold:.2f}), it answers “not enough evidence”."),
        ("Generate", "Qwen2.5-1.5B with our QLoRA adapter writes a JSON verdict citing clause ids."),
        ("Verify", "Every sentence is checked against the clause it cites; fake citations are removed."),
    ]
    flow_html = "".join(f'<div class="st"><div class="n">{i}</div><b>{t}</b><span>{d}</span></div>'
                        for i, (t, d) in enumerate(flow, 1))
    phases = [
        ("Phase 1", "Transformers from scratch",
         ["Encoder (BERT-style) classifies clauses: Refund, Privacy, Warranty, Liability",
          "Decoder (GPT-style) language model on policy sentences",
          "Encoder–decoder rewrites legal clauses in plain English",
          "Hand-written attention, causal & padding masks, positional encoding"]),
        ("Phase 2", "Retrieval-augmented generation",
         ["Section-aware chunks with overlap and source metadata",
          "Hybrid BM25 + dense retrieval with company filtering",
          "Similarity-threshold refusal and clause-id citations",
          "Claim-level citation verification"]),
        ("Phase 3", "QLoRA fine-tuning",
         ["Qwen2.5-1.5B-Instruct in 4-bit (NF4) on a free T4 GPU",
          "LoRA r = 16, α = 32 on all attention and MLP projections",
          "418 instruction examples built from the policies, incl. refusals",
          "Evaluated against the base model on 40 test questions"]),
    ]
    ph_html = "".join(f'<div class="ph"><div class="k">{k}</div><h4>{t}</h4><ul>' +
                      "".join(f"<li>{x}</li>" for x in items) + "</ul></div>" for k, t, items in phases)
    doc_html = "".join(
        f'<div class="doc">{logo(d["company"], 34)}<div><div class="t"><a href="{html.escape(d["url"])}" target="_blank" '
        f'rel="noopener">{html.escape(d["title"])}</a></div><div class="m">{TYPE_LABEL.get(d["policy_type"], "")} · '
        f'{d["chunks"]} chunks</div></div></div>' for d in docs)
    return f"""
<div class="ab">
  <div class="ab-hero"><h2>About this project</h2>
    <p>ClauseCheck answers questions about Terms of Service, privacy policies, refunds and warranties with a clear
    verdict (Yes, No, Conditional or Not enough evidence) and quotes the exact clause it relied on. It was built for the
    DS-462 Generative AI course (Track 2: Legal &amp; Policy Compliance Assistant).</p></div>
  <h3>How an answer is made</h3><div class="flow">{flow_html}</div>
  <h3>What we built</h3><div class="phases">{ph_html}</div>
  <h3>Base model vs fine-tuned</h3>
  <div class="sub">Same retriever, prompt and guardrail; only the LoRA adapter is switched on or off.</div>
  {results_table(results_path)}
  <h3>Documents we indexed</h3>
  <div class="sub">{len(docs)} public policies ({type_txt}), scraped on 16 Dec 2026 and split by section.</div>
  <div class="docs">{doc_html}</div>
  <div class="disc">Not legal advice. Answers are generated from public policy text and can be wrong, so always read
  the cited clause. Company names and logos belong to their owners and are shown only to identify the source documents.</div>
</div>"""


# ---------------------------------------------------------------------------- app
def build_app(rag, results_path: str | None = None) -> gr.Blocks:
    has_adapter = bool(getattr(rag.llm, "has_adapter", False))
    docs = documents(rag.retriever.chunks)
    choices = ["Fine-tuned (LoRA)", "Base model"] if has_adapter else ["Base model"]

    def ask(question, model_choice, k):
        if not question or not question.strip():
            return ('<div class="cc-empty">Type a question above, or pick one of the examples.</div>', "", "",
                    gr.update(visible=False), gr.update(visible=False))
        res = rag.answer(question.strip(), use_adapter=model_choice.startswith("Fine"), k=int(k))
        return (*render(res), gr.update(visible=True), gr.update(visible=True))

    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="stone", radius_size="lg",
                           font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"])
    blocks_kw = {} if GRADIO_6 else {"css": CSS, "theme": theme, "js": FORCE_LIGHT_JS}
    with gr.Blocks(title="ClauseCheck · Policy Compliance Assistant", **blocks_kw) as demo:
        gr.HTML('<div id="topbar"><div class="brand"><span class="mark">§</span>ClauseCheck</div>'
                '<span class="tag">DS-462 · Policy Compliance Assistant</span></div>')
        with gr.Tabs():
            with gr.Tab("Ask"):
                gr.HTML('<div id="hero"><h1>Know what you agreed to.</h1>'
                        '<p>Ask about refunds, warranties, privacy or terms of service. Every answer cites '
                        'the exact clause it comes from.</p></div>')
                with gr.Row(elem_id="ask-row"):
                    q = gr.Textbox(placeholder="e.g. Can I cancel Netflix and get my money back?", show_label=False,
                                   lines=1, max_lines=2, scale=8, container=False, elem_id="ask-box", autofocus=True)
                    btn = gr.Button("Ask", elem_id="ask-btn", scale=1)
                with gr.Row(elem_id="chips"):
                    chip_btns = [gr.Button(e, size="sm") for e in EXAMPLES]
                with gr.Row(elem_id="settings"):
                    model_choice = gr.Radio(choices, value=choices[0], label="Model", scale=3)
                    k = gr.Slider(2, 8, value=rag.k, step=1, label="Clauses (top-k)", scale=2)
                answer = gr.HTML()
                with gr.Accordion("Source clauses", open=True, visible=False, elem_classes=["cc-acc"]) as acc_src:
                    clauses = gr.HTML()
                with gr.Accordion("Raw JSON output", open=False, visible=False, elem_classes=["cc-acc"]) as acc_raw:
                    raw = gr.Code(language="json", show_label=False)
                gr.HTML(sources_strip(docs))
                gr.HTML('<div class="disc">Not legal advice. Always check the cited clause.</div>')
            with gr.Tab("About"):
                gr.HTML(about_html(docs, results_path, rag.threshold))

        outs = [answer, clauses, raw, acc_src, acc_raw]
        btn.click(ask, [q, model_choice, k], outs)
        q.submit(ask, [q, model_choice, k], outs)
        for b, text in zip(chip_btns, EXAMPLES):
            b.click(lambda t=text: t, None, q).then(ask, [q, model_choice, k], outs)
    demo._cc_style = {"css": CSS, "theme": theme, "js": FORCE_LIGHT_JS}
    return demo


def launch_app(demo: gr.Blocks, **kwargs):
    """Gradio 6 takes css/theme in launch(); older versions take them in Blocks()."""
    if GRADIO_6:
        kwargs = {**demo._cc_style, **kwargs}
    return demo.launch(**kwargs)


def main():
    from phase2_rag.generator import LLM
    from phase2_rag.pipeline import PolicyRAG
    from phase2_rag.retriever import HybridRetriever

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="artifacts/index")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--results", default=None, help="results_summary.csv from notebook 06")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    rag = PolicyRAG(HybridRetriever.load(a.index), LLM(adapter_path=a.adapter))
    if a.threshold is not None:
        rag.threshold = a.threshold
    launch_app(build_app(rag, a.results), share=a.share)


if __name__ == "__main__":
    main()
