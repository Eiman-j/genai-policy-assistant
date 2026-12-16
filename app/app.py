"""
Minimal Gradio front-end for the Policy Compliance Assistant.

    question -> verdict badge + cited answer + conditions + expandable source clauses

A toggle switches between the base model and the QLoRA adapter (same loaded weights,
adapter enabled/disabled), so the Base-vs-LoRA difference can be shown live in the demo.

Run from Colab (07_gradio_app.ipynb) or locally:
    python -m app.app --index artifacts/index --adapter artifacts/qlora_adapter
"""
from __future__ import annotations

import argparse
import html
import json
import re

import gradio as gr

BADGE = {
    "Yes": ("#0f7b3f", "#e6f4ea", "Eligible"),
    "No": ("#b3261e", "#fce8e6", "Not eligible"),
    "Conditional": ("#8a5a00", "#fff4d6", "Conditional"),
    "Insufficient evidence": ("#44474e", "#eceff1", "Insufficient evidence"),
    "Invalid": ("#44474e", "#eceff1", "Could not parse answer"),
}

CSS = """
.gradio-container {max-width: 860px !important; margin: auto;}
#title h1 {font-size: 1.5rem; margin-bottom: 0;}
#title p {color: #5f6368; margin-top: 4px;}
.badge {display:inline-block; padding:6px 14px; border-radius:999px; font-weight:600; font-size:0.95rem;}
.meta {color:#5f6368; font-size:0.8rem; margin-top:6px;}
.clause {border-left:3px solid #d0d7de; padding:6px 10px; margin:8px 0; font-size:0.9rem;}
.clause .hdr {font-weight:600; font-size:0.82rem; color:#24292f;}
.cited {border-left-color:#1a73e8; background:#f5f9ff;}
"""

EXAMPLES = [
    "Can I get a refund for a Steam game I played for 3 hours?",
    "Does Apple's limited warranty cover accidental damage?",
    "Does Spotify sell my personal data?",
    "Can I cancel my Adobe subscription and get my money back?",
    "What is Walmart's return window for electronics?",
    "Write me a poem about the sea.",
]


def _link_citations(answer: str) -> str:
    return re.sub(r"\[([A-Za-z0-9_\-]+_c\d{3})\]", r"<code>[\1]</code>", html.escape(answer))


def render(res: dict) -> tuple[str, str, str, str]:
    obj = res.get("parsed") or {}
    v = res.get("verdict", "Invalid")
    fg, bg, label = BADGE.get(v, BADGE["Invalid"])
    model = "LoRA fine-tuned" if res.get("use_adapter") else "Base model"
    meta = (f"{model} · top-1 similarity {res.get('max_dense', 0):.2f} · "
            f"{res.get('latency_s', 0):.1f}s" + (" · refused by similarity threshold" if res.get("refused_by") else ""))
    badge = f'<span class="badge" style="color:{fg};background:{bg}">{label}</span><div class="meta">{meta}</div>'

    answer = obj.get("answer") if isinstance(obj.get("answer"), str) else (res.get("raw_output") or "")
    ans_html = f"<p>{_link_citations(answer)}</p>"
    conds = obj.get("conditions") if isinstance(obj.get("conditions"), list) else []
    if conds:
        ans_html += "<p><b>Conditions / exceptions</b></p><ul>" + "".join(
            f"<li>{html.escape(str(c))}</li>" for c in conds) + "</ul>"
    ver = res.get("verification") or {}
    if ver.get("claim_support_rate") is not None:
        ans_html += (f'<div class="meta">Claim check: {ver["claim_support_rate"]:.0%} of sentences supported by '
                     f'their cited clause</div>')
    if res.get("hallucinated_citations"):
        ans_html += f'<div class="meta">⚠ removed citations to clauses that were not retrieved: ' \
                    f'{", ".join(res["hallucinated_citations"])}</div>'

    cited = set(res.get("cited", []))
    clauses = []
    for h in res.get("retrieved", []):
        cls = "clause cited" if h["chunk_id"] in cited else "clause"
        clauses.append(
            f'<div class="{cls}"><div class="hdr">[{h["chunk_id"]}] {html.escape(h["title"])} › '
            f'{html.escape(h["section"])} <span class="meta">score {h["score"]:.2f}</span>'
            f'{" · cited" if h["chunk_id"] in cited else ""}</div>'
            f'{html.escape(h["text"][:900])}{"…" if len(h["text"]) > 900 else ""} '
            f'<a href="{h["url"]}" target="_blank">source</a></div>')
    raw = json.dumps(obj, indent=2, ensure_ascii=False) if obj else (res.get("raw_output") or "")
    return badge, ans_html, "".join(clauses) or "<p class='meta'>No clauses retrieved.</p>", raw


def build_app(rag) -> gr.Blocks:
    has_adapter = bool(getattr(rag.llm, "has_adapter", False))

    def ask(question, model_choice, k):
        if not question or not question.strip():
            return "", "", "", ""
        res = rag.answer(question.strip(), use_adapter=(model_choice == "LoRA fine-tuned"), k=int(k))
        return render(res)

    with gr.Blocks(css=CSS, title="Policy Compliance Assistant", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Policy Compliance Assistant\nAsk about refunds, warranties, privacy or terms of service. "
                    "Answers come only from the indexed policy documents and cite the exact clause.",
                    elem_id="title")
        with gr.Row():
            q = gr.Textbox(placeholder="e.g. Can I return a used item to IKEA?", show_label=False, scale=5,
                           autofocus=True)
            btn = gr.Button("Ask", variant="primary", scale=1)
        with gr.Row():
            model_choice = gr.Radio(["LoRA fine-tuned", "Base model"] if has_adapter else ["Base model"],
                                    value="LoRA fine-tuned" if has_adapter else "Base model", label="Model")
            k = gr.Slider(2, 8, value=rag.k, step=1, label="Clauses retrieved (top-k)")
        badge = gr.HTML()
        answer = gr.HTML()
        with gr.Accordion("Source clauses", open=False):
            clauses = gr.HTML()
        with gr.Accordion("Raw JSON", open=False):
            raw = gr.Code(language="json")
        gr.Examples(EXAMPLES, inputs=q)
        gr.Markdown("<div class='meta'>Not legal advice. Verdicts are generated from public policy text and "
                    "may be wrong; always check the cited clause.</div>")
        outs = [badge, answer, clauses, raw]
        btn.click(ask, [q, model_choice, k], outs)
        q.submit(ask, [q, model_choice, k], outs)
    return demo


def main():
    from phase2_rag.generator import LLM
    from phase2_rag.pipeline import PolicyRAG
    from phase2_rag.retriever import HybridRetriever

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="artifacts/index")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    retriever = HybridRetriever.load(a.index)
    rag = PolicyRAG(retriever, LLM(adapter_path=a.adapter))
    if a.threshold is not None:
        rag.threshold = a.threshold
    build_app(rag).launch(share=a.share)


if __name__ == "__main__":
    main()
