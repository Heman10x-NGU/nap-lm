"""nap-lm core: a frozen causal LM that re-reads a finished window and rewrites its own KV cache for it.

No weights change. The pieces (DESIGN.md, "Mechanism, stated exactly"):

  awake(model, ids, cache)            ordinary forward of a chunk, reading and extending the cache
  nap(model, window, prefix, writer)  one extra pass over a finished window; returns candidate K/V at layers 13..27
  commit(cache, sl, cand, write)      NEW cache with the window's entries at 13..27 = (1-write)*old + write*cand
  random_edit / rescale_edit / renorm_edit   zero-extra-pass candidates for the controls

A cache here is a plain list with one entry per decoder layer: None, or a (K, V) pair of tensors shaped
[batch, kv_heads, tokens, head_dim], exactly what the stock DynamicCache stores (keys after k_norm and RoPE).
Nothing in this file ever writes into a cache tensor in place: every function that "changes" a cache builds new
tensors and returns a new list, so any cache you hold stays valid.

How a layer is run against a cache. Qwen3Attention.forward (transformers 4.57.6, models/qwen3/modeling_qwen3.py)
calls exactly one method on its cache object, `update(key_states, value_states, layer_idx, cache_kwargs)`, with keys
already normalised per head and rotated, and attends over whatever `update` returns. `_Scratch` implements that one
method: it returns prefix + new (torch.cat, so the prefix tensors are only read) and records `new`, the K/V this one
call writes. Every block call gets its own `_Scratch`, so a second call at the same layer cannot append twice or
leave anything behind. Positions, rotary embeddings and the causal mask are built by `_context` from the absolute
start position, identically for the awake pass and the nap.
"""

from __future__ import annotations

import math
import os

import numpy as np
import torch

MODEL = "Qwen/Qwen3-0.6B-Base"
MODEL_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
N_LAYERS = 28
NAP_LO, NAP_HI = 12, 16      # layers re-run with two steps during a nap: 12, 13, 14, 15
WRITE_LO = 13                # first layer whose window entries a nap rewrites (layer 12's entering state is unchanged)
WRITERS = ("damped", "undamped", "plain")

stats = {"block_calls": 0}   # every decoder-layer call made through this module


# ----------------------------------------------------------------------------- model

def load_model(model_id: str = MODEL, revision: str = MODEL_REVISION, dtype: str | None = None):
    """float32 by default. dtype="float16" (or NAPLM_DTYPE=float16) runs the layers in half precision, for GPUs
    with fp16 tensor cores (a Colab T4); the final norm and the output head are then still applied in float32,
    so the scored log-probabilities are not rounded to half precision. SDPA attention, set explicitly."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, dtype or os.environ.get("NAPLM_DTYPE", "float32"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                 attn_implementation="sdpa")
    model = model.to(device).eval().requires_grad_(False)
    model.config.use_cache = False
    model._head32 = None if dtype == torch.float32 else model.lm_head.weight.detach().float()
    assert len(model.model.layers) == N_LAYERS
    assert all(t == "full_attention" for t in model.config.layer_types)
    return model, tok


def decoder_layers(model):
    return model.model.layers


# ----------------------------------------------------------------------------- one block call

class _Scratch:
    """Stands in for a transformers Cache during ONE decoder-layer call (see module docstring)."""

    def __init__(self, layer_idx: int, prefix):
        self.layer_idx, self.prefix = layer_idx, prefix
        self.written = None   # (K, V) this call wrote, for its own tokens only
        self.full = None      # prefix + written: what the layer attended over

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx != self.layer_idx:
            raise RuntimeError(f"scratch for layer {self.layer_idx} called by layer {layer_idx}")
        if self.written is not None:
            raise RuntimeError("a scratch cache is written once")
        self.written = (key_states, value_states)
        if self.prefix is None:
            self.full = self.written
        else:
            pk, pv = self.prefix
            self.full = (torch.cat([pk, key_states], dim=-2), torch.cat([pv, value_states], dim=-2))
        return self.full


def _context(model, h, start: int) -> dict:
    """Layer kwargs for queries at absolute positions start..start+n-1 that see keys 0..start+n-1.
    Same construction for the awake pass and the nap, so both see the same positions and mask."""
    n, dev = h.shape[1], h.device
    pos = torch.arange(start, start + n, device=dev)
    allowed = torch.arange(start + n, device=dev)[None, :] <= pos[:, None]   # [n, start+n], True = may attend
    position_ids = pos[None]
    # With nothing cached the stock model passes no mask and SDPA runs its own causal kernel (is_causal=True);
    # with a cache it passes this boolean mask. Doing the same keeps awake bit-identical to the stock cached forward.
    mask = None if start == 0 and n > 1 else allowed[None, None]
    return {"attention_mask": mask, "position_ids": position_ids, "cache_position": pos,
            "position_embeddings": model.model.rotary_emb(h, position_ids), "use_cache": True}


def _call(layer, h, prefix, ctx):
    """Run one decoder layer on h against a read-only prefix. Returns (output, (K, V) written, prefix+written)."""
    sc = _Scratch(layer.self_attn.layer_idx, prefix)
    out = layer(h, past_key_values=sc, **ctx)
    out = out[0] if isinstance(out, tuple) else out
    if sc.written is None:
        raise RuntimeError("layer did not write to its cache")
    stats["block_calls"] += 1
    return out, sc.written, sc.full


# ----------------------------------------------------------------------------- cache helpers

def cache_len(cache, lo: int = 0) -> int:
    """Number of cached positions (0 for an empty cache). All held layers >= lo must agree."""
    if cache is None:
        return 0
    lens = {kv[0].shape[-2] for kv in cache[lo:] if kv is not None}
    if len(lens) > 1:
        raise ValueError(f"cache layers disagree on length: {sorted(lens)}")
    return lens.pop() if lens else 0


def truncate(cache, end: int):
    """The cache for positions [0, end): views, never copies (and never written to)."""
    return [None if kv is None else (kv[0][..., :end, :], kv[1][..., :end, :]) for kv in cache]


def window_entries(cache, sl: slice, lo: int = WRITE_LO):
    """{layer: (K, V)} of the window `sl` at layers lo..27."""
    return {l: (cache[l][0][..., sl, :], cache[l][1][..., sl, :]) for l in range(lo, N_LAYERS)}


# ----------------------------------------------------------------------------- awake

@torch.no_grad()  # not inference_mode: keeps version counters, so tests can detect in-place writes
def awake(model, ids, cache=None, lo: int = 0, h=None, read="all"):
    """Ordinary forward of a chunk `ids` [B, n], reading `cache` (positions before the chunk) and extending it.

    Returns (logits, new_cache, window):
      logits     [B, n, V] for read="all", [B, V] for read="last", None for read=None
      new_cache  a new list; the input cache is not modified
      window     {"start", "end", "h12", "h13"}: h12/h13 are the hidden states entering layers 12/13 for these tokens
                 (h12 is what a nap needs)

    lo > 0 starts at layer lo from `h`, the hidden state entering layer lo (then `ids` is unused and `cache` only needs
    layers >= lo). Used by the experiments after a commit: a commit never changes layers 0..12, so for later tokens
    the state entering layer 13 and the K/V of layers 0..12 are exactly those of the unedited run.
    """
    layers = decoder_layers(model)
    cache = [None] * N_LAYERS if cache is None else cache
    start = cache_len(cache, lo)
    if lo == 0:
        h = model.model.embed_tokens(ids)
    ctx = _context(model, h, start)
    new, window = list(cache), {"start": start, "end": start + h.shape[1]}
    for l in range(lo, N_LAYERS):
        if l in (12, 13):
            window[f"h{l}"] = h
        h, _, new[l] = _call(layers[l], h, cache[l], ctx)
    logits = None
    if read is not None:
        hl = h[:, -1] if read == "last" else h
        if h.dtype == torch.float32:
            logits = model.lm_head(model.model.norm(hl))
        else:   # half-precision layers: read out in float32
            logits = torch.nn.functional.linear(model.model.norm(hl.float()).float(), model._head32)
    return logits, new, window


# ----------------------------------------------------------------------------- nap

@torch.no_grad()  # not inference_mode: keeps version counters, so tests can detect in-place writes
def nap(model, window: dict, prefix, writer: str = "damped") -> dict:
    """One extra pass over a finished window. Returns {layer: (K, V)} candidates for layers 13..27.

    window  the `window` dict awake returned for this chunk (its h12 and absolute start)
    prefix  the cache for positions before the window (layers 12..27 used); only read, never extended
    writer  how layers 12..15 are run on the state h entering each:
              damped    y = L(h); m = h + (y-h)/2; h' = m + (L(m)-m)/2     two half-steps (the design)
              undamped  h' = L(L(h))                                        two full steps (the naive loop)
              plain     h' = L(h)                                           one ordinary step (identity test)
            layers 16..27: h' = L(h), one ordinary pass carrying the refined state upward.

    At every layer the K/V written by the FIRST call (on the state entering that layer) is the candidate; the
    second call's writes go to its own scratch and are dropped. Layer 12's first call sees the unchanged h12,
    so layer 12 has no candidate.
    """
    if writer not in WRITERS:
        raise ValueError(f"unknown writer {writer!r}")
    start = window["start"]
    if cache_len(prefix, NAP_LO) != start:
        raise ValueError(f"prefix holds {cache_len(prefix, NAP_LO)} positions, window starts at {start}")
    layers = decoder_layers(model)
    h = window["h12"]
    ctx = _context(model, h, start)
    cand = {}
    for l in range(NAP_LO, N_LAYERS):
        y, written, _ = _call(layers[l], h, prefix[l], ctx)
        if l < NAP_HI and writer == "damped":
            m = h + 0.5 * (y - h)
            y2, _, _ = _call(layers[l], m, prefix[l], ctx)
            y = m + 0.5 * (y2 - m)
        elif l < NAP_HI and writer == "undamped":
            y, _, _ = _call(layers[l], y, prefix[l], ctx)
        if l >= WRITE_LO:
            cand[l] = written
        h = y
    return cand


def nap_block_calls(writer: str) -> int:
    """Block calls one nap makes (the design's count: 2*4 + 12 = 20 for a two-step writer)."""
    per = 1 if writer == "plain" else 2
    return per * (NAP_HI - NAP_LO) + (N_LAYERS - NAP_HI)


# ----------------------------------------------------------------------------- commit and controls

def commit(cache, sl: slice, cand: dict, write: float):
    """A NEW cache in which the window `sl`'s entries at layers 13..27 are (1-write)*old + write*cand, for K and V.
    Layers 0..12 and positions outside the window are the input's own tensors (shared, unmodified).
    The input cache and the candidates are never mutated.

    The blend is computed with torch.lerp, i.e. old + write*(cand-old) (evaluated from the nearer end): the same
    number as (1-write)*old + write*cand up to float rounding, but exactly old when write=0 or cand==old, and exactly
    cand when write=1. Written literally as (1-w)*old + w*cand, 0.95*x + 0.05*x is not always x in float32."""
    new = list(cache)
    for l in range(WRITE_LO, N_LAYERS):
        pair = []
        for old_full, c in zip(cache[l], cand[l]):
            old = old_full[..., sl, :]
            if c.shape != old.shape:
                raise ValueError(f"layer {l}: candidate {tuple(c.shape)} vs window {tuple(old.shape)}")
            # write: a number, or a tensor [rows, 1, 1, 1] giving each batch row its own write fraction
            blend = torch.lerp(old, c, write.to(old.dtype) if torch.is_tensor(write) else float(write))
            pair.append(torch.cat([old_full[..., : sl.start, :], blend, old_full[..., sl.stop :, :]], dim=-2))
        new[l] = tuple(pair)
    return new


def edit_norms(old: dict, cand: dict) -> dict:
    """{layer: (|cand_K-old_K|, |cand_V-old_V|)}, norms over head_dim: one number per batch row, head and token."""
    return {l: tuple((c.float() - o.float()).norm(dim=-1) for o, c in zip(old[l], cand[l])) for l in cand}


def random_edit(old: dict, cand: dict, seed: int) -> dict:
    """Zero-extra-pass control: old + noise, where for every batch row, head, token and layer, separately for K and
    for V, the noise vector has the same norm as cand - old. Seeded. Commit it with the same `write` as the nap."""
    gen = None
    out = {}
    for l in sorted(cand):
        pair = []
        for o, c in zip(old[l], cand[l]):
            if gen is None:
                gen = torch.Generator().manual_seed(int(seed))   # CPU generator: the same noise on every device
            # norms are taken in float32: in half precision the square of a large entry overflows
            eps = torch.randn(o.shape, generator=gen, dtype=torch.float32).to(o.device)
            eps = eps * ((c.float() - o.float()).norm(dim=-1, keepdim=True) / eps.norm(dim=-1, keepdim=True))
            pair.append((o.float() + eps).to(o.dtype))
        out[l] = tuple(pair)
    return out


def rescale_edit(old: dict, cand: dict) -> dict:
    """Zero-extra-pass control: old * r, with r per batch row, per layer and separately for K and V equal to the
    mean over heads and tokens of |cand|/|old| (norms over head_dim). Reproduces the nap's change in size only."""
    out = {}
    for l in sorted(cand):
        pair = []
        for o, c in zip(old[l], cand[l]):
            r = (c.float().norm(dim=-1) / o.float().norm(dim=-1)).mean(dim=(1, 2))   # [B]
            pair.append((o.float() * r[:, None, None, None]).to(o.dtype))
        out[l] = tuple(pair)
    return out


def renorm_edit(old: dict, cand: dict) -> dict:
    """Zero-extra-pass control: every stored vector keeps its direction and takes the length of the nap's candidate,
    separately for every batch row, head, token and layer, for K and for V. If a nap only made some tokens louder
    or quieter, this reproduces it exactly. A stricter size-only control than rescale_edit."""
    return {l: tuple((o.float() * (c.float().norm(dim=-1, keepdim=True) / o.float().norm(dim=-1, keepdim=True))).to(o.dtype)
                     for o, c in zip(old[l], cand[l])) for l in sorted(cand)}


# ----------------------------------------------------------------------------- statistics

def paired(before, after, n_boot: int = 20000, seed: int = 0) -> dict:
    """Paired comparison on identical items: mean of (after - before) with a 95% bootstrap interval over items.
    Works for continuous scores (log-probabilities) and 0/1 scores (accuracy) alike."""
    d = np.asarray(after, float) - np.asarray(before, float)
    n = len(d)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"n": n, "mean": float(d.mean()), "ci95": [float(lo), float(hi)], "sd": float(d.std(ddof=1)) if n > 1 else math.nan}
