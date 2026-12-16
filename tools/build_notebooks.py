"""Generates every notebook of the project.  Run:  python tools/build_notebooks.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from nb import badge, setup_cell, write  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)  # noqa: E731
SNAP = "data/snapshot/policies_snapshot.json"

# =============================================================================================
# 00 - scraper
# =============================================================================================
write(P("data", "00_scrape_policies.ipynb"), [
    ("md", f"""
    # 00 · Scrape public policy documents
    {badge('data/00_scrape_policies.ipynb')}

    Downloads public **Terms of Service, Privacy, Refund and Warranty** pages from ~25 company sites, strips the
    HTML boilerplate and splits each page into its own sections (using the page's headings).
    The result is one dated JSON snapshot: `data/snapshot/policies_snapshot.json`.

    > The repo already contains a committed snapshot, so **you only need to run this to refresh the corpus**.
    > Every later notebook reads the committed snapshot, which keeps the benchmark gold labels valid.
    """),
    ("code", setup_cell(("base", "scrape"), use_drive=False)),
    ("code", """
    from data.scraper import SOURCES, scrape, parse_html, fetch
    import pandas as pd
    pd.DataFrame([s.__dict__ for s in SOURCES])
    """),
    ("md", "### Clean + section-split one page (what the scraper does to every source)"),
    ("code", """
    secs = parse_html(fetch(SOURCES[0].url))
    for s in secs[:4]:
        print(f"--- {s['section_id']} | {s['heading']}\\n{s['text'][:400]}\\n")
    """),
    ("md", "### Scrape everything\nSet `OVERWRITE=True` to replace the committed snapshot (this breaks the benchmark gold labels if the text changed a lot — rerun the benchmark check in notebook 04)."),
    ("code", f"""
    import json, os
    OVERWRITE = False
    snap = scrape()
    out = "{SNAP}" if OVERWRITE else os.path.join(ART, "policies_snapshot_fresh.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(snap, open(out, "w"), indent=1, ensure_ascii=False)
    print("saved", out, "| docs:", len(snap["documents"]), "| failures:", len(snap["failures"]))
    """),
    ("code", """
    rows = [{"doc_id": d["doc_id"], "company": d["company"], "type": d["policy_type"], "sections": len(d["sections"]),
             "words": sum(len(s["text"].split()) for s in d["sections"])} for d in snap["documents"]]
    df = pd.DataFrame(rows); print(df.groupby("type")[["sections", "words"]].sum()); df
    """),
    ("code", """
    # Download the snapshot to your computer (Colab only)
    if "google.colab" in sys.modules:
        from google.colab import files; files.download(out)
    """),
])

# =============================================================================================
# 01 - encoder-only intent classifier
# =============================================================================================
write(P("phase1_transformers", "01_encoder_intent_classifier.ipynb"), [
    ("md", f"""
    # Phase 1a · Encoder-only Transformer (BERT-style): clause intent classification
    {badge('phase1_transformers/01_encoder_intent_classifier.ipynb')}

    **Task:** classify a policy clause as **Refund / Privacy / Warranty / Liability**.

    Everything is implemented from scratch in [`transformer.py`](transformer.py): word tokenizer → token embedding
    × √d + sinusoidal positions → *N* × [pre-LN multi-head self-attention + FFN with residuals] → `[CLS]` → linear head.
    Only a **padding mask** is used (an encoder sees the whole sentence in both directions).

    Labels are weak labels from section headings, keyword hits and the document type (`data_utils.label_section`).
    """),
    ("code", setup_cell(("base",), use_drive=True)),
    ("code", f"""
    import torch, torch.nn.functional as F, numpy as np, collections, os
    from phase1_transformers.transformer import EncoderClassifier, make_padding_mask, count_parameters
    from phase1_transformers.tokenizer import WordTokenizer, pad_batch
    from phase1_transformers.data_utils import build_intent_dataset, split, LABELS
    from phase1_transformers.train_utils import train, plot_losses
    torch.manual_seed(0)
    device = ENV["device"]
    FIG = "phase1_transformers/figures"; os.makedirs(FIG, exist_ok=True)

    data = build_intent_dataset("{SNAP}", max_per_class=600)   # cap the big Privacy class
    train_d, val_d, test_d = split(data)
    print(len(train_d), len(val_d), len(test_d), collections.Counter(LABELS[y] for _, y in data))
    for t, y in data[:3]: print(f"[{{LABELS[y]}}] {{t[:160]}}")
    """),
    ("md", "### Tokenizer (trained on the training split only)"),
    ("code", """
    MAX_LEN = 128
    tok = WordTokenizer.train([t for t, _ in train_d], max_vocab=8000, min_freq=2)
    print("vocab size:", len(tok))
    ex = tok.encode(train_d[0][0], add_cls=True, max_len=MAX_LEN)
    print(ex[:20]); print(tok.decode(ex[:20]))
    """),
    ("md", """
    ### Padding mask sanity check
    `make_padding_mask` returns `(B, 1, 1, T)`: `True` where a key may be attended. The two singleton dims broadcast over
    heads and query positions.
    """),
    ("code", """
    toy = pad_batch([[4, 10, 11, 12], [4, 13]], pad_id=0)
    print(toy); print(make_padding_mask(toy, 0).int().squeeze())
    """),
    ("md", "### Model  (d_model=128, 4 heads, 2 layers, d_ff=512, max_len=128)"),
    ("code", """
    model = EncoderClassifier(len(tok), n_classes=len(LABELS), pad_id=tok.pad_id, d_model=128, n_heads=4,
                              n_layers=2, d_ff=512, max_len=MAX_LEN, dropout=0.1)
    print(model); print(f"trainable parameters: {count_parameters(model):,}")

    def collate(batch):
        ids = pad_batch([tok.encode(t, add_cls=True, max_len=MAX_LEN) for t, _ in batch], tok.pad_id)
        return ids, torch.tensor([y for _, y in batch])

    # Refund is the smallest class -> weight classes by inverse frequency so it isn't ignored.
    counts = torch.bincount(torch.tensor([y for _, y in train_d]), minlength=len(LABELS)).float()
    class_w = (counts.sum() / (len(LABELS) * counts)).to(device)
    print("class weights:", dict(zip(LABELS, class_w.cpu().numpy().round(2))))

    def step_loss(m, b):
        ids, y = b
        return F.cross_entropy(m(ids), y, weight=class_w)   # logits (B, C) vs labels (B,)
    """),
    ("code", """
    hist = train(model, train_d, val_d, collate, step_loss, epochs=12, batch_size=32, lr=5e-4, device=device)
    fig = plot_losses(hist, "Encoder-only intent classifier", f"{FIG}/encoder_loss.png")
    """),
    ("md", "### Test accuracy, macro-F1 and confusion matrix"),
    ("code", """
    @torch.no_grad()
    def predict(texts):
        model.eval()
        ids = pad_batch([tok.encode(t, add_cls=True, max_len=MAX_LEN) for t in texts], tok.pad_id).to(device)
        return torch.softmax(model(ids), -1).cpu()

    probs = predict([t for t, _ in test_d]); pred = probs.argmax(-1).numpy(); gold = np.array([y for _, y in test_d])
    acc = (pred == gold).mean()
    cm = np.zeros((len(LABELS), len(LABELS)), int)
    for g, p in zip(gold, pred): cm[g, p] += 1
    f1s = [2 * cm[i, i] / max(1, cm[i].sum() + cm[:, i].sum()) for i in range(len(LABELS))]
    majority = collections.Counter(gold).most_common(1)[0][1] / len(gold)
    print(f"test accuracy {acc:.3f} | macro-F1 {np.mean(f1s):.3f} | majority-class baseline {majority:.3f}")
    import pandas as pd; pd.DataFrame(cm, index=LABELS, columns=LABELS)
    """),
    ("md", "### Qualitative sanity checks (≥ 3)"),
    ("code", """
    checks = [
        "You can return most items within 30 days of delivery for a full refund to your original payment method.",
        "We collect information about your device, such as your IP address and browser type, and use cookies.",
        "This warranty does not cover damage caused by accident, liquid contact or unauthorized modification.",
        "In no event shall the company be liable for any indirect, incidental or consequential damages.",
        "Subscriptions can be cancelled at any time but fees already paid are non-refundable.",
    ]
    for t, p in zip(checks, predict(checks)):
        top = p.argsort(descending=True)[:2]
        print(f"{LABELS[top[0]]:9s} ({p[top[0]]:.2f}) | 2nd {LABELS[top[1]]:9s} ({p[top[1]]:.2f}) | {t[:80]}")
    """),
    ("md", "### Attention of the `[CLS]` token (last layer, head 0)"),
    ("code", """
    import matplotlib.pyplot as plt
    s = checks[2]; ids = torch.tensor([tok.encode(s, add_cls=True)]).to(device); model.eval(); model(ids)
    att = model.blocks[-1].attn.last_attn[0, 0, 0].cpu().numpy()
    words = [tok.itos[i] for i in ids[0].tolist()]
    plt.figure(figsize=(10, 2)); plt.bar(range(len(words)), att); plt.xticks(range(len(words)), words, rotation=70)
    plt.title("[CLS] attention weights"); plt.tight_layout(); plt.savefig(f"{FIG}/encoder_cls_attention.png", dpi=150)
    """),
    ("code", """
    torch.save({"state_dict": model.state_dict(), "vocab": tok.itos, "labels": LABELS, "history": hist},
               os.path.join(ART, "phase1_encoder.pt"))
    """),
])

# =============================================================================================
# 02 - decoder-only LM
# =============================================================================================
write(P("phase1_transformers", "02_decoder_clause_lm.ipynb"), [
    ("md", f"""
    # Phase 1b · Decoder-only Transformer (GPT-style): next-token LM on policy clauses
    {badge('phase1_transformers/02_decoder_clause_lm.ipynb')}

    A causal language model trained on the sentences of the scraped policies. The key piece is the **causal
    (look-ahead) mask**: position *t* can only attend to positions ≤ *t*, so the model cannot peek at the token it
    must predict. It is combined (logical AND) with the padding mask.
    """),
    ("code", setup_cell(("base",), use_drive=True)),
    ("code", f"""
    import torch, torch.nn.functional as F, math, os, random
    from phase1_transformers.transformer import DecoderLM, make_causal_mask, count_parameters
    from phase1_transformers.tokenizer import WordTokenizer
    from phase1_transformers.data_utils import build_lm_corpus
    from phase1_transformers.train_utils import train, plot_losses
    torch.manual_seed(0); random.seed(0)
    device = ENV["device"]; FIG = "phase1_transformers/figures"; os.makedirs(FIG, exist_ok=True)

    sents = build_lm_corpus("{SNAP}")
    random.shuffle(sents)
    n_val = len(sents) // 10
    val_s, train_s = sents[:n_val], sents[n_val:]
    print(len(train_s), "train sentences |", len(val_s), "val sentences"); print(train_s[0])
    """),
    ("code", """
    BLOCK = 128
    tok = WordTokenizer.train(train_s, max_vocab=8000, min_freq=2)
    def to_blocks(ss):
        stream = []
        for s in ss: stream += tok.encode(s) + [tok.eos_id]      # <eos> separates clauses
        # BLOCK+1 tokens per example: input = x[:-1], target = x[1:]
        return [stream[i:i + BLOCK + 1] for i in range(0, len(stream) - BLOCK - 1, BLOCK)]
    train_b, val_b = to_blocks(train_s), to_blocks(val_s)
    print("vocab", len(tok), "| train blocks", len(train_b), "| val blocks", len(val_b))
    """),
    ("md", "### Causal mask: lower-triangular `(1, 1, T, T)`"),
    ("code", "print(make_causal_mask(6).int()[0, 0])"),
    ("md", "### Model  (d_model=192, 4 heads, 3 layers, d_ff=768, context 128, tied input/output embeddings)"),
    ("code", """
    model = DecoderLM(len(tok), pad_id=tok.pad_id, d_model=192, n_heads=4, n_layers=3, d_ff=768, max_len=BLOCK)
    print(f"trainable parameters: {count_parameters(model):,}")
    collate = lambda b: torch.tensor(b, dtype=torch.long)
    def step_loss(m, x):
        logits = m(x[:, :-1])                                   # (B, T, V)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), ignore_index=tok.pad_id)
    """),
    ("md", "### Proof the mask works: changing a *future* token must not change earlier outputs"),
    ("code", """
    model.eval()
    x = torch.randint(5, len(tok), (1, 12)); y = x.clone(); y[0, 8] = 7     # change token at position 8
    with torch.no_grad(): a, b = model(x), model(y)
    print("positions 0-7 identical:", torch.allclose(a[0, :8], b[0, :8], atol=1e-5),
          "| position 8 changed:", not torch.allclose(a[0, 8], b[0, 8]))
    """),
    ("code", """
    hist = train(model, train_b, val_b, collate, step_loss, epochs=10, batch_size=32, lr=6e-4, device=device)
    plot_losses(hist, "Decoder-only clause LM", f"{FIG}/decoder_loss.png")
    print(f"validation perplexity: {math.exp(hist['val_loss'][-1]):.1f}")
    """),
    ("md", "### Qualitative sanity checks: continue a clause (temperature 0.8, top-k 20)"),
    ("code", """
    torch.manual_seed(1)
    for prompt in ["you may request a refund", "we collect information about", "this warranty does not cover",
                   "you agree that", "if you cancel your subscription"]:
        ids = torch.tensor([tok.encode(prompt)], device=device)
        out = model.generate(ids, max_new_tokens=30, eos_id=tok.eos_id)
        print(f"> {prompt} ... {tok.decode(out[0, ids.size(1):].tolist())}\\n")
    """),
    ("code", """
    torch.save({"state_dict": model.state_dict(), "vocab": tok.itos, "history": hist}, os.path.join(ART, "phase1_decoder.pt"))
    """),
])

# =============================================================================================
# 03 - encoder-decoder simplifier
# =============================================================================================
write(P("phase1_transformers", "03_encdec_clause_simplifier.ipynb"), [
    ("md", f"""
    # Phase 1c · Encoder–Decoder Transformer (T5/BART-style): legal clause → plain English
    {badge('phase1_transformers/03_encdec_clause_simplifier.ipynb')}

    The encoder reads the dense legal clause (padding mask). The decoder generates the plain-English version with
    **causal self-attention** (causal ∧ padding mask on the target) and **cross-attention** to the encoder output
    (source padding mask). Training uses *teacher forcing*: decoder input = `<bos> y1 … yn`, target = `y1 … yn <eos>`.

    Data = template pairs (legal template ↔ hand-written plain version) + real scraped sentences rewritten by a
    rule-based legalese mapper (`data_utils.build_simplification_pairs`).
    """),
    ("code", setup_cell(("base",), use_drive=True)),
    ("code", f"""
    import torch, torch.nn.functional as F, os, random
    from phase1_transformers.transformer import Seq2SeqTransformer, count_parameters
    from phase1_transformers.tokenizer import WordTokenizer, pad_batch
    from phase1_transformers.data_utils import build_simplification_pairs, split
    from phase1_transformers.train_utils import train, plot_losses
    from evaluation.metrics import rouge_l
    torch.manual_seed(0); device = ENV["device"]; FIG = "phase1_transformers/figures"; os.makedirs(FIG, exist_ok=True)

    pairs = build_simplification_pairs("{SNAP}", n_template=4000)
    train_d, val_d, test_d = split(pairs)
    print(len(train_d), len(val_d), len(test_d))
    for s, t in train_d[:3]: print("LEGAL:", s, "\\nPLAIN:", t, "\\n")
    """),
    ("code", """
    SRC_LEN, TGT_LEN = 96, 64
    tok = WordTokenizer.train([s for s, _ in train_d] + [t for _, t in train_d], max_vocab=8000, min_freq=2)
    def collate(batch):
        src = pad_batch([tok.encode(s, max_len=SRC_LEN) for s, _ in batch], tok.pad_id)
        tgt = pad_batch([tok.encode(t, add_bos=True, add_eos=True, max_len=TGT_LEN) for _, t in batch], tok.pad_id)
        return src, tgt
    def step_loss(m, b):
        src, tgt = b
        logits = m(src, tgt[:, :-1])                 # teacher forcing: input <bos> y1..y(n-1)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1), ignore_index=tok.pad_id)
    print("vocab", len(tok))
    """),
    ("md", "### Model (d_model=192, 4 heads, 3 encoder + 3 decoder layers, d_ff=768)"),
    ("code", """
    model = Seq2SeqTransformer(len(tok), tok.pad_id, d_model=192, n_heads=4, n_enc_layers=3, n_dec_layers=3,
                               d_ff=768, max_len=128)
    print(f"trainable parameters: {count_parameters(model):,}")
    hist = train(model, train_d, val_d, collate, step_loss, epochs=12, batch_size=64, lr=5e-4, device=device)
    plot_losses(hist, "Encoder-decoder clause simplifier", f"{FIG}/encdec_loss.png")
    """),
    ("md", "### Test-set ROUGE-L and qualitative sanity checks"),
    ("code", """
    def simplify(texts):
        src = pad_batch([tok.encode(s, max_len=SRC_LEN) for s in texts], tok.pad_id).to(device)
        out = model.greedy_decode(src, tok.bos_id, tok.eos_id, max_len=TGT_LEN)
        return [tok.decode(o[1:].tolist()) for o in out]
    preds = simplify([s for s, _ in test_d[:300]])
    print("test ROUGE-L:", round(sum(rouge_l(p, t) for p, (_, t) in zip(preds, test_d)) / len(preds), 3))
    for (s, t), p in list(zip(test_d, preds))[:4]:
        print("LEGAL :", s, "\\nGOLD  :", t, "\\nMODEL :", p, "\\n")
    """),
    ("code", """
    # Unseen, hand-written clauses
    for s, p in zip(unseen := [
        "In the event that the Customer wishes to cancel the membership, the Customer shall notify the Provider prior to the renewal date.",
        "The Seller shall not be liable for any consequential damages arising out of the use of the device.",
        "Personal information shall be retained only for as long as is necessary to fulfil the purposes for which it was collected.",
    ], simplify(unseen)):
        print("LEGAL :", s, "\\nMODEL :", p, "\\n")
    """),
    ("md", "### Cross-attention map (last decoder layer, head 0): which source words each output word looks at"),
    ("code", """
    import matplotlib.pyplot as plt
    s = unseen[1]; src = torch.tensor([tok.encode(s, max_len=SRC_LEN)], device=device)
    out = model.greedy_decode(src, tok.bos_id, tok.eos_id, max_len=TGT_LEN)
    model.eval(); memory, m = model.encode(src); model.decode(out[:, :-1], memory, m)
    att = model.decoder[-1].cross_attn.last_attn[0, 0].cpu().numpy()
    plt.figure(figsize=(9, 5)); plt.imshow(att, aspect="auto", cmap="Blues")
    plt.xticks(range(src.size(1)), [tok.itos[i] for i in src[0].tolist()], rotation=80)
    plt.yticks(range(out.size(1) - 1), [tok.itos[i] for i in out[0, 1:].tolist()])
    plt.title("cross-attention"); plt.tight_layout(); plt.savefig(f"{FIG}/encdec_cross_attention.png", dpi=150)
    """),
    ("code", """
    torch.save({"state_dict": model.state_dict(), "vocab": tok.itos, "history": hist}, os.path.join(ART, "phase1_encdec.pt"))
    """),
])

# =============================================================================================
# 04 - RAG pipeline
# =============================================================================================
write(P("phase2_rag", "04_rag_pipeline.ipynb"), [
    ("md", f"""
    # Phase 2 · Hybrid RAG with clause citations and an "Insufficient evidence" guardrail
    {badge('phase2_rag/04_rag_pipeline.ipynb')}

    1. **Ingestion & chunking** – section-aware chunks with overlap + metadata (doc, company, section id/heading, URL).
    2. **Indexing** – `bge-small-en-v1.5` embeddings in a FAISS inner-product index **+ BM25** (hybrid, bonus).
    3. **Retrieval evaluation** – Recall@k / MRR on the 40-question benchmark; dense vs BM25 vs hybrid, top-k and
       chunk-size ablations.
    4. **Guardrail calibration** – similarity threshold below which the system answers "Insufficient evidence".
    5. **Grounded generation** – Qwen2.5-1.5B-Instruct, JSON answer with inline `[chunk_id]` citations.

    Runtime: GPU (T4) recommended for step 5; steps 1–4 also run on CPU.
    """),
    ("code", setup_cell(("base", "rag"), use_drive=True)),
    ("code", f"""
    import json, os, numpy as np, pandas as pd, matplotlib.pyplot as plt
    from phase2_rag.chunking import build_chunks, citation_label
    from phase2_rag.retriever import HybridRetriever, recall_at_k, reciprocal_rank
    from phase2_rag.benchmark import load_benchmark, resolve_gold
    FIG = "phase2_rag/figures"; os.makedirs(FIG, exist_ok=True)
    SNAP = "{SNAP}"

    chunks = build_chunks(SNAP, max_words=180, overlap_words=40)
    df = pd.DataFrame(chunks); df["words"] = df.text.str.split().str.len()
    print(len(chunks), "chunks from", df.doc_id.nunique(), "documents"); print(df.words.describe().round(1))
    c = chunks[5]; print(json.dumps({{k: v for k, v in c.items() if k != "text"}}, indent=1)); print(c["text"][:500])
    print("citation label:", citation_label(c))
    """),
    ("md", "### Build the hybrid index and save it (Drive)"),
    ("code", """
    retriever = HybridRetriever(chunks, device=ENV["device"])
    retriever.save(os.path.join(ART, "index"))
    r = retriever.search("Can I get a refund on Steam if I played the game for less than two hours?", k=3)
    print("max dense similarity:", round(r["max_dense"], 3), "| company filter:", r["companies"])
    for h in r["hits"]: print(f"{h['rank']}. {h['chunk_id']:32s} score={h['score']:.3f} dense={h['dense']:.3f} | {h['section']}")
    """),
    ("md", "### Benchmark: gold clauses resolved from evidence phrases"),
    ("code", """
    bench = resolve_gold(load_benchmark("phase2_rag/benchmark.json"), chunks)
    print(pd.Series([b["type"] for b in bench]).value_counts().to_dict())
    missing = [b["id"] for b in bench if b["gold_doc"] and not b["gold_chunks"]]
    print("items whose evidence was not found in the corpus:", missing or "none")
    """),
    ("md", "### Retrieval evaluation: dense vs BM25 vs hybrid, Recall@k and MRR"),
    ("code", """
    answerable = [b for b in bench if b["gold_chunks"]]
    def eval_retrieval(retr, mode, ks=(1, 3, 5, 8), alpha=0.6, items=None):
        rows = {f"Recall@{k}": [] for k in ks}; rows["MRR"] = []
        for b in (items or answerable):
            ids = [h["chunk_id"] for h in retr.search(b["question"], k=max(ks), mode=mode, alpha=alpha)["hits"]]
            for k in ks: rows[f"Recall@{k}"].append(recall_at_k(ids, b["gold_chunks"], k))
            rows["MRR"].append(reciprocal_rank(ids, b["gold_chunks"]))
        return {k: float(np.mean(v)) for k, v in rows.items()}
    ret_table = pd.DataFrame({m: eval_retrieval(retriever, m) for m in ["bm25", "dense", "hybrid"]}).T.round(3)
    ret_table.to_csv(os.path.join(ART, "retrieval_modes.csv")); ret_table
    """),
    ("code", """
    ax = ret_table[["Recall@1", "Recall@3", "Recall@5", "Recall@8"]].T.plot(marker="o", figsize=(6, 3.8))
    ax.set_ylabel("Recall"); ax.set_title("Retrieval: BM25 vs dense vs hybrid"); ax.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{FIG}/retrieval_modes.png", dpi=150)
    """),
    ("md", "### Ablations: hybrid weight α and chunk size"),
    ("code", """
    alpha_rows = {a: eval_retrieval(retriever, "hybrid", ks=(5,), alpha=a) for a in [0.0, 0.3, 0.5, 0.6, 0.7, 0.9, 1.0]}
    pd.DataFrame(alpha_rows).T.rename_axis("alpha (dense weight)").round(3)
    """),
    ("code", """
    size_rows = {}
    for mw, ov in [(100, 20), (180, 40), (300, 60)]:
        ch = build_chunks(SNAP, max_words=mw, overlap_words=ov)
        rt = HybridRetriever(ch, device=ENV["device"])
        b2 = resolve_gold(load_benchmark("phase2_rag/benchmark.json"), ch)
        items = [b for b in b2 if b["gold_chunks"]]
        size_rows[f"{mw} words / {ov} overlap ({len(ch)} chunks)"] = eval_retrieval(rt, "hybrid", ks=(1, 3, 5), items=items)
    chunk_table = pd.DataFrame(size_rows).T.round(3); chunk_table.to_csv(os.path.join(ART, "chunk_size_ablation.csv")); chunk_table
    """),
    ("md", """
    ### Guardrail: calibrate the similarity threshold
    For every benchmark question we take the best dense cosine similarity. A good threshold keeps answerable questions
    above it and pushes off-topic ones below it. We pick the value with the best balanced accuracy
    (questions that need the LLM to refuse — e.g. a company we don't index — are left to the prompt rule).
    """),
    ("code", """
    for b in bench: b["max_dense"] = retriever.search(b["question"], k=1)["max_dense"]
    inn = [b["max_dense"] for b in bench if b["type"] != "out_of_scope"]
    out = [b["max_dense"] for b in bench if b["type"] == "out_of_scope"]
    grid = np.arange(0.40, 0.80, 0.01)
    bal = [(np.mean(np.array(inn) >= t) + np.mean(np.array(out) < t)) / 2 for t in grid]
    THRESHOLD = float(round(grid[int(np.argmax(bal))], 2))
    plt.figure(figsize=(6, 3.5)); plt.hist(inn, bins=20, alpha=.7, label="in-scope / edge"); plt.hist(out, bins=20, alpha=.7, label="out-of-scope")
    plt.axvline(THRESHOLD, color="k", ls="--", label=f"threshold={THRESHOLD}"); plt.xlabel("max cosine similarity"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{FIG}/threshold_calibration.png", dpi=150)
    print("chosen threshold:", THRESHOLD, "| balanced accuracy:", round(max(bal), 3))
    json.dump({"threshold": THRESHOLD, "k": 5, "mode": "hybrid", "alpha": 0.6}, open(os.path.join(ART, "rag_config.json"), "w"))
    """),
    ("md", "### Grounded generation with the base LLM (Qwen2.5-1.5B-Instruct, 4-bit)"),
    ("code", """
    from phase2_rag.generator import LLM
    from phase2_rag.pipeline import PolicyRAG
    from phase2_rag.prompts import build_messages
    llm = LLM(hf_token=ENV["hf_token"])
    rag = PolicyRAG(retriever, llm, k=5, threshold=THRESHOLD)
    # The exact prompt the model sees:
    print(build_messages("Can I get a refund for a Steam game?", rag.retrieve("Can I get a refund for a Steam game?")["hits"][:2])[1]["content"][:1500])
    """),
    ("code", """
    demo_qs = ["Can I get a refund for a Steam game I played for 3 hours?",
               "Does Apple's limited warranty cover accidental damage?",
               "Does Spotify sell my personal data?",
               "What is Walmart's return window for electronics?",       # company not indexed -> should refuse
               "Who won the football world cup in 2018?"]                 # off-topic -> threshold refusal
    for q in demo_qs:
        res = rag.answer(q, use_adapter=False)
        print("Q:", q, "\\n  verdict:", res["verdict"], "| json_ok:", res["json_ok"], "| refused_by:", res["refused_by"],
              "| cited:", res["cited"])
        print("  ", (res["parsed"] or {}).get("answer", res["raw_output"]), "\\n")
    """),
])

# =============================================================================================
# 05 - QLoRA
# =============================================================================================
write(P("phase3_peft", "05_qlora_finetune.ipynb"), [
    ("md", f"""
    # Phase 3 · QLoRA fine-tuning of Qwen2.5-1.5B-Instruct for cited JSON answers
    {badge('phase3_peft/05_qlora_finetune.ipynb')}

    **Goal:** teach the small model the *output contract* of our RAG pipeline: a single JSON object with a
    Yes/No/Conditional/Insufficient-evidence verdict, inline `[chunk_id]` citations, word-for-word quotes, listed
    conditions, and refusals when the context is about another company or off-topic.

    **Runtime → Change runtime type → T4 GPU.** Training takes ~30–45 min on a free T4.
    The adapter is saved to Google Drive (`artifacts/qlora_adapter`).
    """),
    ("code", setup_cell(("base", "rag", "peft"), use_drive=True)),
    ("md", "### 1. Instruction dataset (300–800 examples)\nBuilt from the corpus by `build_sft_dataset.py`; benchmark sections are excluded to avoid test leakage. The validation split is exported to `sft_val_review.csv` for **manual verification**."),
    ("code", f"""
    import os, json, collections
    import subprocess, sys
    if not os.path.exists("phase3_peft/data/sft_train.jsonl"):   # committed in the repo; rebuild only if missing
        subprocess.run([sys.executable, "-m", "phase3_peft.build_sft_dataset", "--snapshot", "{SNAP}"], check=True)
    from phase3_peft.sft_utils import load_jsonl, tokenize_example, CompletionCollator, trainable_report
    train_rows, val_rows = load_jsonl("phase3_peft/data/sft_train.jsonl"), load_jsonl("phase3_peft/data/sft_val.jsonl")
    print(len(train_rows), "train |", len(val_rows), "val")
    print(collections.Counter(r["meta"]["verdict"] for r in train_rows))
    ex = train_rows[0]; print(ex["messages"][1]["content"][-700:]); print("TARGET:", ex["messages"][2]["content"])
    """),
    ("md", "### 2. Tokenise with the chat template; loss only on the assistant (JSON) tokens"),
    ("code", """
    import torch, numpy as np
    from transformers import AutoTokenizer
    BASE = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(BASE, token=ENV["hf_token"])
    tok.pad_token = tok.pad_token or tok.eos_token
    MAX_LEN = 2048
    train_tok = [tokenize_example(r, tok, MAX_LEN) for r in train_rows]
    val_tok = [tokenize_example(r, tok, MAX_LEN) for r in val_rows]
    lens = [len(t["input_ids"]) for t in train_tok]
    print("tokens per example: mean", int(np.mean(lens)), "| max", max(lens))
    t0 = train_tok[0]; n_lab = sum(l != -100 for l in t0["labels"])
    print(f"example 0: {len(t0['input_ids'])} tokens, {n_lab} of them are trained on (the JSON answer)")
    """),
    ("md", """
    ### 3. 4-bit base model + LoRA adapters
    | setting | value | why |
    |---|---|---|
    | quantisation | NF4, double-quant, fp16 compute | fits a 1.5B model + activations in a 15 GB T4 |
    | rank r | 16 | enough capacity for a format/style task, tiny adapter (~18M params) |
    | alpha α | 32 | scale α/r = 2, the common QLoRA default |
    | dropout | 0.05 | small dataset, light regularisation |
    | target modules | q,k,v,o,gate,up,down proj | all linear layers (QLoRA paper: better than attention-only) |
    """),
    ("code", """
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map="auto", token=ENV["hf_token"])
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, LoraConfig(**LORA))
    model.print_trainable_parameters()
    rep = trainable_report(model); print(rep)
    print("note: 4-bit weights are stored packed, so 'total' counts each 4-bit matrix at half size.")
    """),
    ("md", "### 4. Training configuration"),
    ("code", """
    import dataclasses
    from transformers import Trainer, TrainingArguments
    OUT = os.path.join(ART, "qlora_run")
    cfg = dict(
        output_dir=OUT, num_train_epochs=2, per_device_train_batch_size=2, per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,            # effective batch 16
        learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.05, weight_decay=0.0,
        fp16=True, optim="paged_adamw_8bit", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, eval_strategy="steps", eval_steps=10, save_strategy="no",
        report_to="none", remove_unused_columns=False)
    # transformers v5 renamed a few arguments; adapt so this cell works on any recent version.
    valid = {f.name for f in dataclasses.fields(TrainingArguments)}
    if "warmup_ratio" not in valid:        # v5: warmup_steps accepts a ratio in [0, 1)
        cfg["warmup_steps"] = cfg.pop("warmup_ratio")
    if "eval_strategy" not in valid:       # older versions
        cfg["evaluation_strategy"] = cfg.pop("eval_strategy")
    args = TrainingArguments(**{k: v for k, v in cfg.items() if k in valid})
    trainer = Trainer(model=model, args=args, train_dataset=train_tok, eval_dataset=val_tok,
                      data_collator=CompletionCollator(tok.pad_token_id))
    model.config.use_cache = False
    trainer.train()
    """),
    ("md", "### 5. Loss curves + save adapter and hyper-parameter log"),
    ("code", """
    import matplotlib.pyplot as plt
    logs = trainer.state.log_history
    tr = [(l["step"], l["loss"]) for l in logs if "loss" in l]; ev = [(l["step"], l["eval_loss"]) for l in logs if "eval_loss" in l]
    os.makedirs("phase3_peft/figures", exist_ok=True)
    plt.figure(figsize=(6, 3.8)); plt.plot(*zip(*tr), label="train"); plt.plot(*zip(*ev), marker="s", label="validation")
    plt.xlabel("optimizer step"); plt.ylabel("loss (assistant tokens)"); plt.title("QLoRA fine-tuning"); plt.grid(alpha=.3); plt.legend()
    plt.tight_layout(); plt.savefig("phase3_peft/figures/qlora_loss.png", dpi=150)

    ADAPTER = os.path.join(ART, "qlora_adapter")
    model.save_pretrained(ADAPTER); tok.save_pretrained(ADAPTER)
    hp = {"base_model": BASE, "lora": LORA, "quantization": "4-bit NF4 + double quant, fp16 compute",
          "epochs": args.num_train_epochs, "lr": args.learning_rate, "warmup": 0.05, "effective_batch": 16, "max_len": MAX_LEN,
          "train_examples": len(train_tok), "val_examples": len(val_tok), **rep,
          "final_train_loss": tr[-1][1], "final_eval_loss": ev[-1][1]}
    json.dump(hp, open(os.path.join(ART, "qlora_hyperparams.json"), "w"), indent=1)
    json.dump(hp, open("phase3_peft/qlora_hyperparams.json", "w"), indent=1); hp
    """),
    ("md", "### 6. Quick check on the validation split: base vs adapter JSON validity"),
    ("code", """
    from phase2_rag.output_parsing import extract_json, schema_errors, normalise_verdict
    model.eval(); model.config.use_cache = True
    def gen(msgs, adapter=True):
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        x = tok(p, return_tensors="pt").to(model.device)
        import contextlib
        with (contextlib.nullcontext() if adapter else model.disable_adapter()), torch.no_grad():
            o = model.generate(**x, max_new_tokens=320, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
    rows = []
    for r in val_rows[:20]:
        gold = json.loads(r["messages"][-1]["content"])
        for name, ad in (("base", False), ("lora", True)):
            obj, strict = extract_json(gen(r["messages"][:-1], ad))
            rows.append({"model": name, "json_ok": strict and not schema_errors(obj),
                         "verdict_ok": bool(obj) and normalise_verdict(obj.get("verdict")) == gold["verdict"]})
    import pandas as pd; pd.DataFrame(rows).groupby("model").mean()
    """),
])

# =============================================================================================
# 06 - evaluation
# =============================================================================================
write(P("evaluation", "06_evaluate_base_vs_lora.ipynb"), [
    ("md", f"""
    # Evaluation · Base RAG vs QLoRA RAG on the 40-question benchmark
    {badge('evaluation/06_evaluate_base_vs_lora.ipynb')}

    Same retriever, same prompt, same threshold; only the adapter is switched on/off.
    Track-2 metrics: **JSON schema compliance, eligibility accuracy (Yes/No/Conditional), exact clause citation
    precision, missed policy exceptions**, plus refusal accuracy, claim-level faithfulness, verbatim-quote accuracy,
    ROUGE-L and BERTScore. Ends with an automatic root-cause breakdown of the failures.

    Needs: `artifacts/index`, `artifacts/rag_config.json` (notebook 04) and `artifacts/qlora_adapter` (notebook 05).
    """),
    ("code", setup_cell(("base", "rag", "eval"), use_drive=True)),
    ("code", """
    import json, os, numpy as np, pandas as pd, matplotlib.pyplot as plt
    from phase2_rag.retriever import HybridRetriever
    from phase2_rag.generator import LLM
    from phase2_rag.pipeline import PolicyRAG
    from phase2_rag.benchmark import load_benchmark, resolve_gold
    from evaluation.metrics import score_item, summarise, confusion, bootstrap_ci
    FIG = "evaluation/figures"; os.makedirs(FIG, exist_ok=True)
    cfg = json.load(open(os.path.join(ART, "rag_config.json")))
    retriever = HybridRetriever.load(os.path.join(ART, "index"), device=ENV["device"])
    llm = LLM(adapter_path=os.path.join(ART, "qlora_adapter"), hf_token=ENV["hf_token"])
    rag = PolicyRAG(retriever, llm, k=cfg["k"], threshold=cfg["threshold"], mode=cfg["mode"], alpha=cfg["alpha"])
    bench = resolve_gold(load_benchmark("phase2_rag/benchmark.json"), retriever.chunks)
    lookup = rag.lookup
    print(len(bench), "questions | threshold", cfg["threshold"])
    """),
    ("md", "### Run both systems (results are cached to Drive so a disconnect doesn't lose work)"),
    ("code", """
    from tqdm.auto import tqdm
    CACHE = os.path.join(ART, "eval_runs.jsonl")
    done = {}
    if os.path.exists(CACHE):
        for line in open(CACHE): r = json.loads(line); done[(r["system"], r["id"])] = r
    with open(CACHE, "a") as f:
        for system, ad in (("Base RAG", False), ("LoRA RAG", True)):
            for b in tqdm(bench, desc=system):
                if (system, b["id"]) in done: continue
                res = rag.answer(b["question"], use_adapter=ad)
                rec = {"system": system, "id": b["id"], **{k: v for k, v in res.items() if k != "retrieved"},
                       "retrieved_ids": [h["chunk_id"] for h in res["retrieved"]]}
                f.write(json.dumps(rec) + "\\n"); done[(system, b["id"])] = rec
    """),
    ("code", """
    rows = []
    for system in ("Base RAG", "LoRA RAG"):
        for b in bench:
            r = done[(system, b["id"])]
            rows.append({"system": system, **score_item(b, r, lookup)})
    scores = pd.DataFrame(rows)
    summary = pd.DataFrame({s: summarise(g) for s, g in scores.groupby("system")})
    summary["Δ (LoRA − Base)"] = summary["LoRA RAG"] - summary["Base RAG"]
    summary.round(3).to_csv("evaluation/results_summary.csv"); scores.to_csv("evaluation/results_per_question.csv", index=False)
    summary.round(3).to_csv(os.path.join(ART, "results_summary.csv"))   # Drive copy: the app's About page reads it
    summary.round(3)
    """),
    ("md", "### 95% bootstrap confidence intervals (40 questions is small — report the uncertainty)"),
    ("code", """
    ci = {}
    for col in ["json_ok", "verdict_correct", "cite_precision", "missed_exception"]:
        for s, g in scores.groupby("system"):
            lo, hi = bootstrap_ci(g[col].dropna().tolist()); ci[(col, s)] = f"{g[col].mean():.2f} [{lo:.2f}, {hi:.2f}]"
    pd.Series(ci).unstack()
    """),
    ("md", "### Breakdown by question type and verdict confusion matrices"),
    ("code", """
    scores.groupby(["type", "system"])[["json_ok", "verdict_correct", "cite_precision", "refused"]].mean().round(2)
    """),
    ("code", """
    for s, g in scores.groupby("system"):
        print(s); display(confusion(g))
    """),
    ("code", """
    key = ["JSON schema compliance", "Eligibility accuracy (answerable)", "Refusal accuracy (unanswerable)",
           "Exact clause citation precision", "Claim-level support (faithfulness)", "Missed-exception rate (lower=better)"]
    ax = summary.loc[key, ["Base RAG", "LoRA RAG"]].plot.barh(figsize=(7.5, 4.2), color=["#9aa0a6", "#1a73e8"])
    ax.set_xlim(0, 1); ax.invert_yaxis(); ax.set_title("Base RAG vs QLoRA RAG (40 queries)"); ax.grid(axis="x", alpha=.3)
    plt.tight_layout(); plt.savefig(f"{FIG}/base_vs_lora.png", dpi=150)
    """),
    ("md", "### BERTScore (optional, ~1 min on GPU)"),
    ("code", """
    try:
        from bert_score import score as bscore
        for s in ("Base RAG", "LoRA RAG"):
            preds, refs = [], []
            for b in bench:
                if b["gold_verdict"] == "Insufficient evidence": continue
                p = done[(s, b["id"])].get("parsed") or {}
                preds.append(str(p.get("answer", ""))); refs.append(b["reference"])
            P, R, F = bscore(preds, refs, lang="en", model_type="distilbert-base-uncased", verbose=False)
            summary.loc["BERTScore F1", s] = F.mean().item()
        summary.loc["BERTScore F1", "Δ (LoRA − Base)"] = summary.loc["BERTScore F1", "LoRA RAG"] - summary.loc["BERTScore F1", "Base RAG"]
        summary.round(3).to_csv("evaluation/results_summary.csv"); summary.round(3).to_csv(os.path.join(ART, "results_summary.csv"))
    except Exception as e:
        print("BERTScore skipped:", e)
    summary.round(3)
    """),
    ("md", """
    ### Error analysis: automatic root-cause labels
    | label | meaning |
    |---|---|
    | `retrieval_miss` | no gold clause in the top-k context → generator could not succeed |
    | `false_refusal_threshold` | answerable question refused by the similarity threshold |
    | `format_error` | output not valid JSON / schema |
    | `wrong_verdict` | gold clause retrieved but verdict wrong |
    | `wrong_citation` | verdict right but cited clause is not a gold clause |
    | `missed_exception` | verdict right but a key condition/exception is missing |
    | `should_refuse` | unanswerable question answered anyway (hallucination risk) |
    """),
    ("code", """
    def root_cause(b, r, s):
        if b["gold_verdict"] == "Insufficient evidence":
            return "ok" if r["verdict"] == "Insufficient evidence" else "should_refuse"
        if r.get("refused_by") == "threshold": return "false_refusal_threshold"
        if not s["json_ok"] and r["verdict"] == "Invalid": return "format_error"
        if not set(r["retrieved_ids"]) & set(b["gold_chunks"]): return "retrieval_miss"
        if not s["verdict_correct"]: return "wrong_verdict"
        if s.get("cite_recall", 1) == 0: return "wrong_citation"
        if s.get("missed_exception", 0) == 1: return "missed_exception"
        return "ok"
    sc = {(r["system"], r["id"]): r for r in rows}
    causes = pd.DataFrame([{"system": s, "id": b["id"], "cause": root_cause(b, done[(s, b["id"])], sc[(s, b["id"])])}
                           for s in ("Base RAG", "LoRA RAG") for b in bench])
    causes.to_csv("evaluation/root_causes.csv", index=False)
    causes.pivot_table(index="cause", columns="system", aggfunc="size", fill_value=0)
    """),
    ("md", "### Concrete failure cases (pick 2–3 for the report and the video)"),
    ("code", """
    fails = causes[(causes.system == "LoRA RAG") & (causes.cause != "ok")]
    for _, f in fails.head(6).iterrows():
        b = next(x for x in bench if x["id"] == f.id); r = done[("LoRA RAG", f.id)]
        print(f"=== {f.id} [{f.cause}]  {b['question']}")
        print("gold:", b["gold_verdict"], b["gold_chunks"], "| exceptions:", b.get("exceptions"))
        print("pred:", r["verdict"], "| cited:", r["cited"], "| retrieved:", r["retrieved_ids"])
        print("answer:", (r.get("parsed") or {}).get("answer", r.get("raw_output")), "\\n")
    """),
])

# =============================================================================================
# 07 - app
# =============================================================================================
write(P("app", "07_gradio_app.ipynb"), [
    ("md", f"""
    # Demo · Gradio front-end (RAG + QLoRA adapter)
    {badge('app/07_gradio_app.ipynb')}

    Runs the final assistant (ClauseCheck) with a public `*.gradio.live` link. It has an **Ask** tab and an **About** tab describing the project. Open **Settings** to switch between the fine-tuned and base model live. Needs the index + config (notebook 04) and the adapter (notebook 05) in Drive.
    """),
    ("code", setup_cell(("base", "rag", "app"), use_drive=True)),
    ("code", """
    import json, os
    from phase2_rag.retriever import HybridRetriever
    from phase2_rag.generator import LLM
    from phase2_rag.pipeline import PolicyRAG
    from app.app import build_app, launch_app
    cfg = json.load(open(os.path.join(ART, "rag_config.json")))
    adapter = os.path.join(ART, "qlora_adapter")
    rag = PolicyRAG(HybridRetriever.load(os.path.join(ART, "index"), device=ENV["device"]),
                    LLM(adapter_path=adapter if os.path.exists(adapter) else None, hf_token=ENV["hf_token"]),
                    k=cfg["k"], threshold=cfg["threshold"], mode=cfg["mode"], alpha=cfg["alpha"])
    demo = build_app(rag, results_path=os.path.join(ART, "results_summary.csv"))  # About page shows notebook 06 results
    launch_app(demo, share=True, debug=False)
    """),
])
