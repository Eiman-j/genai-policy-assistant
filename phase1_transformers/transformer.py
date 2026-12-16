"""
Minimal Transformer building blocks implemented from scratch in PyTorch.

Nothing here uses nn.Transformer / nn.MultiheadAttention: every piece (embeddings,
sinusoidal positional encoding, scaled dot-product multi-head attention, FFN,
residual + LayerNorm, padding and causal masks) is written out explicitly.

References (design follows, code is our own):
  * Vaswani et al., "Attention Is All You Need", 2017.
  * Harvard NLP, "The Annotated Transformer" (http://nlp.seas.harvard.edu/annotated-transformer/).
  * A. Karpathy, minGPT (https://github.com/karpathy/minGPT).

Shape legend used in the comments:
  B = batch size, T = sequence length (Tq queries / Tk keys), D = d_model,
  H = number of heads, Dh = D // H (head dimension), V = vocab size, C = classes.

We use the *pre-LayerNorm* variant (LN -> sublayer -> residual add), which trains
more stably than post-LN for small models without learning-rate warm-up tricks.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------
def make_padding_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """True where attention is ALLOWED.

    ids: (B, Tk) token ids  ->  mask: (B, 1, 1, Tk)
    The two singleton dims broadcast over heads (H) and query positions (Tq), so
    every query is blocked from attending to <pad> keys.
    """
    return (ids != pad_id)[:, None, None, :]


def make_causal_mask(T: int, device=None) -> torch.Tensor:
    """Lower-triangular look-ahead mask.  (1, 1, T, T), True on/below the diagonal.

    Row i (query position i) may only see columns 0..i, i.e. the past and itself.
    """
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None, :, :]


# ---------------------------------------------------------------------------
# Embeddings + positional encoding
# ---------------------------------------------------------------------------
class SinusoidalPositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/D)),  PE(pos, 2i+1) = cos(...)."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)                                  # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))  # (D/2,)
        pe = torch.zeros(max_len, d_model)                                         # (max_len, D)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)              # (1, max_len, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)  ->  (B, T, D)
        return x + self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):
    """Token lookup table scaled by sqrt(D) (as in the original paper) + positions."""

    def __init__(self, vocab_size: int, d_model: int, max_len: int, dropout: float, pad_id: int):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # Init with std 1/sqrt(D): after the sqrt(D) scaling below the embeddings have unit variance, and
        # when the table is tied to the output layer the initial logits stay ~N(0, 1).  PyTorch's default
        # N(0, 1) init would give logits with std ~sqrt(D) and a first-epoch loss in the hundreds.
        nn.init.normal_(self.tok.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.tok.weight[pad_id].zero_()
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.scale = math.sqrt(d_model)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        # ids: (B, T) -> (B, T, D)
        return self.drop(self.pos(self.tok(ids) * self.scale))


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------
def scaled_dot_product_attention(q, k, v, mask=None, dropout: nn.Module | None = None):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(Dh)) V

    q: (B, H, Tq, Dh)   k, v: (B, H, Tk, Dh)   mask: broadcastable to (B, H, Tq, Tk)
    returns out: (B, H, Tq, Dh) and the attention weights (B, H, Tq, Tk).
    """
    dh = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(dh)          # (B, H, Tq, Tk)
    if mask is not None:
        # Blocked positions get -inf so softmax gives them exactly 0 probability.
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    # A query row that is fully masked (e.g. a <pad> query) produces NaNs; zero them.
    attn = torch.nan_to_num(attn, nan=0.0)
    if dropout is not None:
        attn = dropout(attn)
    return attn @ v, attn                                      # (B, H, Tq, Dh)


class MultiHeadAttention(nn.Module):
    """Projects to H heads, runs attention in parallel, concatenates, projects back."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.dh = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.last_attn = None  # kept for visualisation in the notebooks

    def _split(self, x):
        # (B, T, D) -> (B, H, T, Dh)
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.dh).transpose(1, 2)

    def forward(self, x_q, x_kv, mask=None):
        # x_q: (B, Tq, D) provides queries; x_kv: (B, Tk, D) provides keys/values.
        # Self-attention: x_q is x_kv.  Cross-attention: x_kv is the encoder output.
        q, k, v = self._split(self.w_q(x_q)), self._split(self.w_k(x_kv)), self._split(self.w_v(x_kv))
        out, attn = scaled_dot_product_attention(q, k, v, mask, self.attn_drop)
        self.last_attn = attn.detach()
        B, _, Tq, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.h * self.dh)  # concat heads: (B, Tq, D)
        return self.w_o(out)


class FeedForward(nn.Module):
    """Position-wise FFN: Linear(D -> d_ff) -> GELU -> Linear(d_ff -> D)."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)  # (B, T, D) -> (B, T, D)


# ---------------------------------------------------------------------------
# Blocks (pre-LN residual)
# ---------------------------------------------------------------------------
class EncoderBlock(nn.Module):
    """x -> x + SelfAttn(LN(x)) -> x + FFN(LN(x))   (bidirectional, padding mask only)."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, mask))     # residual connection 1
        x = x + self.drop(self.ffn(self.ln2(x)))     # residual connection 2
        return x


class DecoderBlock(nn.Module):
    """Masked self-attention, optional cross-attention to an encoder, then FFN.

    With cross_attention=False this is a GPT block (decoder-only model).
    """

    def __init__(self, d_model, n_heads, d_ff, dropout, cross_attention: bool = False):
        super().__init__()
        self.ln1, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross = cross_attention
        if cross_attention:
            self.ln2 = nn.LayerNorm(d_model)
            self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, y, self_mask, memory=None, memory_mask=None):
        # y: (B, Tt, D) target-side states; memory: (B, Ts, D) encoder output.
        h = self.ln1(y)
        y = y + self.drop(self.self_attn(h, h, self_mask))                 # causal self-attention
        if self.cross:
            # Queries from the decoder, keys/values from the encoder output.
            y = y + self.drop(self.cross_attn(self.ln2(y), memory, memory_mask))
        y = y + self.drop(self.ffn(self.ln3(y)))
        return y


# ---------------------------------------------------------------------------
# 1) Encoder-only (BERT-style) sequence classifier
# ---------------------------------------------------------------------------
class EncoderClassifier(nn.Module):
    """Prepends a [CLS] token; the final [CLS] state is fed to a linear classifier."""

    def __init__(self, vocab_size, n_classes, pad_id, d_model=128, n_heads=4, n_layers=2,
                 d_ff=512, max_len=128, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.emb = TokenEmbedding(vocab_size, d_model, max_len, dropout, pad_id)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, ids):
        # ids: (B, T), ids[:, 0] is [CLS]
        mask = make_padding_mask(ids, self.pad_id)            # (B, 1, 1, T)
        x = self.emb(ids)                                      # (B, T, D)
        for blk in self.blocks:
            x = blk(x, mask)
        cls = self.ln_f(x[:, 0])                               # (B, D)
        return self.head(cls)                                  # (B, C) logits


# ---------------------------------------------------------------------------
# 2) Decoder-only (GPT-style) causal language model
# ---------------------------------------------------------------------------
class DecoderLM(nn.Module):
    def __init__(self, vocab_size, pad_id, d_model=192, n_heads=4, n_layers=3, d_ff=768,
                 max_len=128, dropout=0.1):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.emb = TokenEmbedding(vocab_size, d_model, max_len, dropout, pad_id)
        self.blocks = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.tok.weight  # weight tying (input & output embeddings)

    def forward(self, ids):
        B, T = ids.shape
        # Causal AND padding: a position sees only earlier, non-pad tokens.
        mask = make_causal_mask(T, ids.device) & make_padding_mask(ids, self.pad_id)  # (B, 1, T, T)
        x = self.emb(ids)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.lm_head(self.ln_f(x))                      # (B, T, V)

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=40, temperature=0.8, top_k=20, eos_id=None):
        """Autoregressive sampling: feed the sequence, sample the next token, append, repeat."""
        self.eval()
        for _ in range(max_new_tokens):
            ctx = ids[:, -self.max_len:]
            logits = self(ctx)[:, -1, :] / max(temperature, 1e-5)    # (B, V) - last position only
            if top_k:
                kth = torch.topk(logits, top_k).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)      # (B, 1)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return ids


# ---------------------------------------------------------------------------
# 3) Encoder-Decoder (T5/BART-style) seq2seq model
# ---------------------------------------------------------------------------
class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, pad_id, d_model=192, n_heads=4, n_enc_layers=3, n_dec_layers=3,
                 d_ff=768, max_len=128, dropout=0.1):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        # Source and target share one vocabulary, so they share one embedding table.
        self.emb = TokenEmbedding(vocab_size, d_model, max_len, dropout, pad_id)
        self.encoder = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_enc_layers)])
        self.decoder = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff, dropout, cross_attention=True)
                                      for _ in range(n_dec_layers)])
        self.ln_enc, self.ln_dec = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.emb.tok.weight

    def encode(self, src):
        src_mask = make_padding_mask(src, self.pad_id)                  # (B, 1, 1, Ts)
        x = self.emb(src)
        for blk in self.encoder:
            x = blk(x, src_mask)
        return self.ln_enc(x), src_mask                                  # memory: (B, Ts, D)

    def decode(self, tgt_in, memory, src_mask):
        Tt = tgt_in.size(1)
        tgt_mask = make_causal_mask(Tt, tgt_in.device) & make_padding_mask(tgt_in, self.pad_id)  # (B,1,Tt,Tt)
        y = self.emb(tgt_in)
        for blk in self.decoder:
            # src_mask (B,1,1,Ts) stops cross-attention from looking at source padding.
            y = blk(y, tgt_mask, memory, src_mask)
        return self.lm_head(self.ln_dec(y))                              # (B, Tt, V)

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src, bos_id, eos_id, max_len=64):
        self.eval()
        memory, src_mask = self.encode(src)
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, memory, src_mask)[:, -1].argmax(-1, keepdim=True)  # (B, 1)
            nxt = nxt.masked_fill(done[:, None], self.pad_id)
            ys = torch.cat([ys, nxt], 1)
            done |= nxt.squeeze(1) == eos_id
            if done.all():
                break
        return ys


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
