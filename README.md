# Policy Compliance Assistant (DS-462 GenAI Project · Track 2)

An end-to-end assistant that answers questions about **Terms of Service, privacy policies, refund policies and
warranties** with a structured eligibility verdict (**Yes / No / Conditional / Insufficient evidence**), JSON
output and exact clause citations. It is built in three phases, as the handout requires:

| Phase | What | Where |
|---|---|---|
| 1 · Foundations | Encoder-only, decoder-only and encoder-decoder Transformers written from scratch in PyTorch | `phase1_transformers/` |
| 2 · Knowledge grounding | Hybrid BM25 + dense RAG, section-aware chunks, `[chunk_id]` citations, similarity-threshold refusal, claim-level citation checks | `phase2_rag/` |
| 3 · Model adaptation | QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on 414 cited-JSON examples (358 train, 56 verified val) | `phase3_peft/` |
| Evaluation | Base RAG vs QLoRA RAG on a 40-question benchmark + root-cause error analysis | `evaluation/` |
| Demo UI | Minimal Gradio app with a Base / LoRA toggle | `app/` |

Bonus items covered: hybrid retrieval (BM25 + dense), Gradio UI, automated claim-level citation verification.

## Run it on Colab (in this order)

| # | Notebook | Runtime | Time |
|---|---|---|---|
| 00 | [Scrape policies](data/00_scrape_policies.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eiman-j/genai-policy-assistant/blob/main/data/00_scrape_policies.ipynb) | CPU | optional, ~2 min |
| 01 | [Encoder: intent classifier](phase1_transformers/01_encoder_intent_classifier.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eiman-j/genai-policy-assistant/blob/main/phase1_transformers/01_encoder_intent_classifier.ipynb) | CPU / T4 | ~3 min |
| 02 | [Decoder: clause LM](phase1_transformers/02_decoder_clause_lm.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eiman-j/genai-policy-assistant/blob/main/phase1_transformers/02_decoder_clause_lm.ipynb) | T4 | ~5 min |
| 03 | [Encoder-decoder: simplifier](phase1_transformers/03_encdec_clause_simplifier.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eiman-j/genai-policy-assistant/blob/main/phase1_transformers/03_encdec_clause_simplifier.ipynb) | T4 | ~5 min |
| 04 | [RAG pipeline](phase2_rag/04_rag_pipeline.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eiman-j/genai-policy-assistant/blob/main/phase2_rag/04_rag_pipeline.ipynb) | T4 | ~10 min |
| 05 | [QLoRA fine-tuning](phase3_peft/05_qlora_finetune.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eiman-j/genai-policy-assistant/blob/main/phase3_peft/05_qlora_finetune.ipynb) | **T4** | ~40 min |
| 06 | [Evaluate Base vs LoRA](evaluation/06_evaluate_base_vs_lora.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eiman-j/genai-policy-assistant/blob/main/evaluation/06_evaluate_base_vs_lora.ipynb) | **T4** | ~20 min |
| 07 | [Gradio demo](app/07_gradio_app.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Eiman-j/genai-policy-assistant/blob/main/app/07_gradio_app.ipynb) | **T4** | live |

**What you need to do**
1. *Runtime → Change runtime type → T4 GPU* (free tier is enough).
2. Run the first cell of each notebook. It clones this repo, installs packages and mounts Google Drive
   (click **Allow** in the pop-up). Everything a later notebook needs (index, adapter, results) is saved to
   `MyDrive/genai-policy-assistant/artifacts/`, so it survives Colab disconnects.
3. Optional: add a Hugging Face token as a Colab secret named `HF_TOKEN` (🔑 icon, turn on *Notebook access*).
   The default model is public, so this is only needed if you switch to a gated model such as Llama-3.2.

The first cell needs no edits: it uses `main`, and falls back to the development branch if `main` does not have the code yet.

## Architecture

```mermaid
flowchart LR
    Q[User question] --> R{Hybrid retriever}
    subgraph Index["Index (built once, saved to Drive)"]
        S[Scraped policy snapshot] --> C[Section-aware chunks + metadata]
        C --> E[bge-small embeddings / FAISS]
        C --> B[BM25]
    end
    E --> R
    B --> R
    R -->|top-1 cosine < threshold| X[Insufficient evidence]
    R -->|top-k clauses| P[Citation prompt: JSON schema]
    P --> L[Qwen2.5-1.5B-Instruct 4-bit + QLoRA adapter]
    L --> J[JSON parse + schema check]
    J --> G[Drop citations not in context]
    G --> V[Claim-level citation verification]
    V --> UI[Gradio UI: verdict badge, answer, cited clauses]
```

## Repository layout

```
data/
  scraper.py                    # fetch + clean + split pages into sections
  00_scrape_policies.ipynb
  snapshot/policies_snapshot.json   # committed, dated corpus snapshot
phase1_transformers/
  transformer.py                # attention, masks, positional encoding, blocks, 3 models (from scratch)
  tokenizer.py                  # word-level tokenizer (from scratch)
  data_utils.py                 # weak-label intent data, LM corpus, simplification pairs
  train_utils.py                # training loop + loss-curve plots
  01_/02_/03_*.ipynb            # one notebook per variant
phase2_rag/
  chunking.py  retriever.py  prompts.py  generator.py  output_parsing.py  verify.py  pipeline.py
  benchmark.json                # 40 curated questions with gold evidence and verdicts
  benchmark.py                  # resolves gold evidence phrases -> chunk ids
  04_rag_pipeline.ipynb
phase3_peft/
  build_sft_dataset.py          # (question + context) -> cited JSON instruction data
  sft_utils.py                  # chat-template formatting, completion-only labels, collator
  data/sft_train.jsonl  sft_val.jsonl  sft_val_review.csv
  05_qlora_finetune.ipynb
evaluation/
  metrics.py                    # Track-2 metrics + bootstrap CIs
  06_evaluate_base_vs_lora.ipynb
app/
  app.py                        # Gradio UI
  07_gradio_app.ipynb
colab_setup.py                  # first-cell helper (packages, Drive, HF token)
tools/build_notebooks.py        # regenerates all notebooks from one script
```

## Data

`data/scraper.py` tries ~25 public policy pages (Steam, Apple, IKEA, Epic Games, Adobe, Patagonia, Netflix,
Spotify, Google, Microsoft, Dropbox, GitHub, Discord, Reddit, Etsy, Shopify, Mozilla). It removes navigation,
cookie banners, scripts and footers, then splits each page at its own `h1`–`h4` headings, so every section keeps
its heading as metadata. The dated snapshot is committed so results are reproducible even if a site changes its
text or starts blocking scrapers. Pages rendered only by JavaScript or that block scrapers are skipped and listed under `failures`. The committed snapshot (scraped 2026-12-16) holds **15 documents** from Apple, Netflix, Spotify, Google, Microsoft, GitHub, Discord, Reddit and Shopify: 9 terms of service, 6 privacy policies and the Apple limited warranty. Refund and cancellation rules come from the payment sections of the terms. After scraping, `postprocess_sections` removes repeated paragraphs (some pages hide every country version in tabs), re-joins hard-wrapped lines, and re-splits pages without heading tags on numbered headings such as "2. Subscription Terms".

## Phase 1 · Transformers from scratch

All three models share the blocks in `transformer.py`. Nothing uses `nn.Transformer` or `nn.MultiheadAttention`.

| | Encoder-only | Decoder-only | Encoder-decoder |
|---|---|---|---|
| Task | clause intent: Refund / Privacy / Warranty / Liability | next-token LM on policy clauses | legal clause → plain English |
| Masks | padding | causal ∧ padding | src padding; tgt causal ∧ padding; cross-attn src padding |
| Size | d=128, 4 heads, 2 layers, d_ff=512, len 128 | d=192, 4 heads, 3 layers, d_ff=768, len 128 | d=192, 4 heads, 3+3 layers, d_ff=768 |
| Output | `[CLS]` → linear | tied LM head, top-k sampling | greedy decoding |

The committed notebooks include outputs from a CPU run on the real snapshot (encoder ≈ 0.88 test accuracy and 0.85 macro-F1
vs 0.43 majority baseline; decoder validation perplexity ≈ 108; encoder-decoder converges in ~5 epochs).
Each notebook shows the train/validation loss curves (saved to `phase1_transformers/figures/`), at least 3
qualitative sanity checks, and a mask test. For example, the decoder notebook proves that changing a future token
does not change earlier outputs. Design references: *Attention Is All You Need* (Vaswani et al., 2017),
Harvard NLP's *Annotated Transformer*, and Karpathy's *minGPT*. The code is our own.

## Phase 2 · RAG

- **Chunking:** chunks never cross a section boundary. Each window is ~180 words on sentence boundaries with
  40 words of overlap. Metadata: `chunk_id`, `doc_id`, company, policy type, `section_id` (used as the "page" for
  HTML), section heading, URL.
- **Retrieval:** `BAAI/bge-small-en-v1.5` + FAISS `IndexFlatIP` (cosine), plus BM25. Scores are fused as
  `α·dense + (1−α)·minmax(BM25)` with α = 0.6. If the question names a company ("Steam", "iPhone"), retrieval
  is restricted to that company's documents.
- **Guardrails:** (1) if the best dense similarity is below a threshold calibrated on the benchmark, the system
  returns *Insufficient evidence* without calling the LLM; (2) the prompt tells the model to refuse when the
  clauses are about another company; (3) citations to clauses that were not retrieved are removed;
  (4) every answer sentence is checked against the clause it cites (`verify.py`).
- **Output contract:**
  `{"verdict": "...", "answer": "... [chunk_id]", "conditions": [...], "citations": [{"chunk_id": "...", "quote": "..."}]}`
- **Ablations (WP3):** BM25 vs dense vs hybrid, top-k ∈ {1,3,5,8}, α sweep, chunk size 100/180/300 words.

## Phase 3 · QLoRA

| Setting | Value |
|---|---|
| Base model | Qwen2.5-1.5B-Instruct, 4-bit NF4 + double quantisation, fp16 compute |
| LoRA | r = 16, α = 32, dropout 0.05, targets q/k/v/o/gate/up/down projections (~1.2% of parameters trainable) |
| Training | 2 epochs, lr 2e-4 cosine, warm-up 5%, effective batch 16, paged AdamW 8-bit, gradient checkpointing |
| Loss | completion-only: system/context tokens are masked to −100, so only the JSON answer is learned |

**Dataset (`build_sft_dataset.py`).** 414 examples (358 train, 56 manually verified validation), about a quarter of them refusals. "Yes" examples are capped at ~45% of the answerable ones so the model doesn't learn a Yes-bias. The script finds rule sentences
in the corpus ("you may…", "you cannot…", "we do not…", "…non-refundable"). It turns each one into a question
that names the company, derives the verdict from negation and condition cues, and writes a cited answer with a
verbatim quote. The gold clause is shuffled in among 2–4 distractor clauses, as in real retrieval. Refusal
examples pair questions with other companies' clauses or with off-topic questions. Sections used by the
benchmark are excluded, so there is no test leakage.

**Manual check of the validation split.** All 60 generated validation examples were read by hand against their
clauses. 34 were correct as generated, 22 were fixed (garbled or vague questions, a wrong verdict, truncated
conditions, a spliced quote) and 4 were dropped (two vague, one duplicate, one garbled), leaving **56** verified
examples: Yes 17, No 12, Conditional 11, Insufficient evidence 16. Every quote was re-checked to be verbatim from
its clause. The per-example log, with the reason for each fix or drop, is `phase3_peft/data/sft_val_review.csv`.
Note: re-running `build_sft_dataset.py` regenerates both splits and overwrites these manual fixes.

## Evaluation (Track 2 metrics)

`06_evaluate_base_vs_lora.ipynb` runs the same 40 questions through both systems. The questions are 26 in-scope,
6 edge cases (a company that is not indexed, a trick condition) and 8 out-of-scope. It reports:

- JSON schema compliance
- eligibility accuracy (Yes / No / Conditional)
- refusal accuracy
- exact clause citation precision and section-level citation precision
- verbatim quote accuracy
- claim-level support (faithfulness)
- exception recall / missed-exception rate
- ROUGE-L and BERTScore
- latency

It also gives 95% bootstrap confidence intervals, confusion matrices, a bar chart, and an automatic root-cause
label for every failure (retrieval miss, false refusal, format error, wrong verdict, wrong citation, missed
exception, should-have-refused).

## Limitations (for the report)

- Phase-1 intent labels are weak labels (keywords + headings), so the classifier partly learns those keywords.
  The simplification pairs are mostly template-based (only ~80 come from real sentences), so the encoder-decoder
  scores a near-perfect test ROUGE-L on held-out *template* pairs but falls back to template phrases on genuinely
  new clauses (see the "unseen" cell in notebook 03). This is a useful failure case for the report.
- The fine-tuning data is generated by rules, and its verdicts come from surface cues ("unless", "within"), so
  complex clauses can be labelled wrongly. This is why the validation split needs manual verification.
- A 1.5B model can still misread multi-condition clauses. The threshold guardrail cannot catch questions that
  look in-domain but are unanswerable. Those depend on the prompt rule and the adapter.
- Policies change. Results describe the dated snapshot, not the live pages.

Not legal advice.
