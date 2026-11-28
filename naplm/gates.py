"""Rung 2: trained gates that decide, per dimension, how much of a nap's candidate to keep (DESIGN.md, "Rung 2").

  NapGates       keep = sigmoid(w1*c + w2*o + b),   new = keep*old + (1-keep)*cand
  RescaleGates   new = old * 2*sigmoid(w1*o + w2*o + b)      control: zero extra passes, never sees a nap
  gates=None     bypass: every window's entries are stored exactly as written, i.e. the untouched base model

Parameters are held as tensors shaped [15, 2, 8, 128]: layer 13..27, K/V, KV head, head dimension. Per layer and per
K/V that is one value per dimension of the 8 x 128 = 1,024 stored dimensions, so w1, w2 and b together hold
3 x 1,024 x 2 x 15 = 92,160 numbers for either kind of gate.

c and o are the candidate and old entries divided by a fixed per-dimension scale (`scale`, a buffer, not trained):
the RMS of the base model's stored entries at that layer, K/V and dimension over a few calibration documents
(`calibrate_scale`). It exists only because raw key entries reach about 480, which would saturate the sigmoid. It is
an addition to DESIGN.md, which writes the gate on raw entries.

The forward used for training and evaluation, for a document of W windows of WINDOW tokens (`base_pass`, `stream`):
  1. no gradient: the plain model reads the document window by window (exactly as rung1.base_pass). This gives the
     states entering layers 12 and 13 for every token, the layer-12 cache, and the base per-token loss. No edit ever
     touches layers 0..12, so these are valid for every arm.
  2. for w = 0..W-1 in order: read window w from layer 13 up against the cache built so far, whose earlier windows are
     gated (window w's logits and its own entries at layers 13..27); then, without gradient and against the detached
     history, the nap candidate for window w exactly as core.nap computes it; then commit window w through the gates.
  3. loss: mean next-token cross-entropy over the positions in windows 1..W-1 (window 0 is read before any nap).
APPROXIMATION: the nap candidate is computed under no_grad from the detached history, so no gradient flows through
it. The candidate of window w does depend on the gates (it reads the gated windows before w); that dependence is
left out of the gradient. It is the only stop-gradient. tests/test_gates.py, test d, measures its size.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import core
from .core import N_LAYERS, NAP_LO, WRITE_LO
from .facts import WINDOW

N_GATED = N_LAYERS - WRITE_LO          # 15 gated layers: 13..27
KV_HEADS, HEAD_DIM = 8, 128
SHAPE = (N_GATED, 2, KV_HEADS, HEAD_DIM)
INIT_KEEP = 0.95                       # nap gates start by writing 5% of the candidate


def logit(p: float) -> float:
    if p >= 1.0:
        return math.inf
    if p <= 0.0:
        return -math.inf
    return math.log(p / (1.0 - p))


# ----------------------------------------------------------------------------- gates

class _Gates(torch.nn.Module):
    kind = ""
    uses_nap = False

    def __init__(self, scale):
        super().__init__()
        scale = torch.as_tensor(scale, dtype=torch.float32)
        if tuple(scale.shape) != SHAPE or not bool((scale > 0).all()):
            raise ValueError(f"scale must be positive and shaped {SHAPE}")
        self.register_buffer("scale", scale.clone())
        self.w1 = torch.nn.Parameter(torch.zeros(SHAPE))
        self.w2 = torch.nn.Parameter(torch.zeros(SHAPE))
        self.b = torch.nn.Parameter(torch.zeros(SHAPE))

    @staticmethod
    def _at(t, l: int, i: int):
        """[1, heads, 1, dim] slice for layer l, K (i=0) or V (i=1), broadcasting over batch and tokens."""
        return t[l - WRITE_LO, i][None, :, None, :]

    def commit(self, l: int, i: int, old, cand):
        """Returns (new entries, the per-entry gate value: keep for NapGates, the factor for RescaleGates)."""
        raise NotImplementedError


class NapGates(_Gates):
    """keep = sigmoid(w1*cand/scale + w2*old/scale + b); new = keep*old + (1-keep)*cand.
    Initialised w1 = w2 = 0, b = logit(0.95): 5% of the candidate is written at the start."""
    kind = "nap"
    uses_nap = True

    def __init__(self, scale, keep: float = INIT_KEEP):
        super().__init__(scale)
        with torch.no_grad():
            self.b.fill_(logit(keep))

    def commit(self, l, i, old, cand):
        s = self._at(self.scale, l, i)
        keep = torch.sigmoid(self._at(self.w1, l, i) * (cand / s) + self._at(self.w2, l, i) * (old / s)
                             + self._at(self.b, l, i))
        # written literally: with keep exactly 1 (b = +inf) this is exactly old, with keep exactly 0 exactly cand
        return keep * old + (1 - keep) * cand, keep


def constant_nap_gates(scale, write: float) -> NapGates:
    """Untrained napping on every window at a fixed write fraction: w1 = w2 = 0 and keep = sigmoid(b) = 1 - write
    (b = +inf for write 0, -inf for write 1, so the ends are exact). constant_nap_gates(s, 0.05) is NapGates(s) as
    initialised."""
    return NapGates(scale, keep=1.0 - write)


class RescaleGates(_Gates):
    """Control, zero extra passes: new = old * 2*sigmoid(w1*o + w2*o + b) with o = old/scale. w1 and w2 multiply the
    same input; both are kept so the parameter count equals NapGates'. Initialised w1 = w2 = b = 0: the factor is
    exactly 1 (identity) and its gradient is not zero. It never sees a nap."""
    kind = "control"
    uses_nap = False

    def commit(self, l, i, old, cand=None):
        o = old / self._at(self.scale, l, i)
        f = 2 * torch.sigmoid(self._at(self.w1, l, i) * o + self._at(self.w2, l, i) * o + self._at(self.b, l, i))
        return old * f, f


def make_gates(kind: str, scale) -> _Gates:
    return {"nap": NapGates, "control": RescaleGates}[kind](scale)


def save_gates(gates: _Gates, path, **extra):
    torch.save({"kind": gates.kind, "state": {k: v.detach().cpu() for k, v in gates.state_dict().items()}, **extra},
               path)


def load_gates(path, device=None) -> _Gates:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    g = make_gates(ck["kind"], ck["state"]["scale"])
    g.load_state_dict(ck["state"])
    return g.to(device) if device is not None else g


def n_params(gates: _Gates) -> int:
    return sum(p.numel() for p in gates.parameters())


# ----------------------------------------------------------------------------- calibration

@torch.no_grad()
def calibrate_scale(model, docs, n_windows: int):
    """[15, 2, 8, 128]: per layer 13..27, per K/V, per dimension, the RMS of the base model's stored entries over
    every token of `docs` (each read window by window, as everywhere else)."""
    sq = torch.zeros(SHAPE, dtype=torch.float64, device=model.device)
    n = 0
    for ids in docs:
        ids = torch.as_tensor(ids, dtype=torch.long, device=model.device)[None]
        cache = None
        for w in range(n_windows):
            _, cache, _ = core.awake(model, ids[:, w * WINDOW : (w + 1) * WINDOW], cache, read=None)
        for l in range(WRITE_LO, N_LAYERS):
            for i in (0, 1):
                sq[l - WRITE_LO, i] += cache[l][i].double().pow(2).sum(dim=(0, 2))
        n += ids.shape[1]
    return (sq / n).sqrt().float()


# ----------------------------------------------------------------------------- forward

def _targets(ids, w: int):
    """Next-token targets for the positions of window w (the document's last position has none)."""
    return ids[0, w * WINDOW + 1 : (w + 1) * WINDOW + 1]


def _nll_sum(logits, tgt):
    """Summed cross-entropy of the first len(tgt) positions of one window's logits [1, WINDOW, V]."""
    return F.cross_entropy(logits[0, : len(tgt)], tgt, reduction="sum")


@torch.no_grad()
def base_pass(model, ids, tail=None, loss: bool = True) -> dict:
    """Step 1, no gradient. ids [1, W*WINDOW] (W = number of windows); tail [1, m] an optional question read after
    the document. Each window is read through all 28 layers against the base cache, as rung1.base_pass does.

    Returns {"ids", "n_windows", "h12": [W], "h13": [W], "k12": layer-12 (K, V) of the document,
             "nll": [W] summed base cross-entropy per window (None for window 0 or if loss=False), "count": [W],
             "tail_h13", "tail_logits"}.
    """
    n_windows = ids.shape[1] // WINDOW
    assert ids.shape[1] == n_windows * WINDOW
    cache, out = None, {"ids": ids, "n_windows": n_windows, "h12": [], "h13": [], "nll": [], "count": []}
    for w in range(n_windows):
        want = loss and w >= 1
        lg, cache, win = core.awake(model, ids[:, w * WINDOW : (w + 1) * WINDOW], cache, read="all" if want else None)
        out["h12"].append(win["h12"])
        out["h13"].append(win["h13"])
        tgt = _targets(ids, w)
        out["nll"].append(_nll_sum(lg, tgt).item() if want else None)
        out["count"].append(len(tgt))
        del lg
    out["k12"] = cache[NAP_LO]
    if tail is not None:
        lg, _, qwin = core.awake(model, tail, cache, read="last")
        out["tail_h13"], out["tail_logits"] = qwin["h13"], lg
    return out


def base_loss(base: dict, loss_from: int = 1) -> float:
    """Mean base cross-entropy over windows loss_from..W-1."""
    w = range(loss_from, base["n_windows"])
    return sum(base["nll"][i] for i in w) / sum(base["count"][i] for i in w)


def _read_up(model, h, cache, start: int, read):
    """Layers 13..27 over a chunk whose state entering layer 13 is h, reading `cache` (gradients flow through both).
    The same calls as core.awake(lo=13), without its no_grad. Returns (logits, {layer: (K, V) written})."""
    layers = core.decoder_layers(model)
    ctx = core._context(model, h, start)
    written = {}
    for l in range(WRITE_LO, N_LAYERS):
        h, written[l], _ = core._call(layers[l], h, cache[l], ctx)
    logits = None
    if read == "all":
        logits = model.lm_head(model.model.norm(h))
    elif read == "last":
        logits = model.lm_head(model.model.norm(h[:, -1]))
    return logits, written


def stream(model, base: dict, gates, loss_from: int = 1, tail: bool = False, cands=None, keep_stats=None,
           return_logits: bool = False) -> dict:
    """Steps 2 and 3 for one document (see the module docstring). Gradients reach the gates if grad mode is on.

    gates         None (bypass), NapGates (nap on every window) or RescaleGates (no nap)
    tail          also read the question stored in base (base_pass(..., tail=...)) after the last window; no nap
    cands         per-window candidates to use instead of running the nap (tests: freeze the candidates)
    keep_stats    a dict to which per (layer, K/V) sums of the gate value and entry counts are added
    Returns {"loss": mean cross-entropy over windows loss_from..W-1 (a tensor), "nll": [W] summed per window
             (tensors, None before loss_from), "count": [W], "cands": [W] candidates used (nap gates only),
             "tail_logits", "logits": [W] (if return_logits)}.
    """
    ids, n_windows = base["ids"], base["n_windows"]
    c = [None] * N_LAYERS               # gated cache; layers 13..27 only
    out = {"nll": [], "count": [], "cands": [], "logits": []}
    for w in range(n_windows):
        s = w * WINDOW
        want = w >= loss_from
        logits, written = _read_up(model, base["h13"][w], c, s, "all" if (want or return_logits) else None)
        tgt = _targets(ids, w)
        out["nll"].append(_nll_sum(logits, tgt) if want else None)
        out["count"].append(len(tgt))
        if return_logits:
            out["logits"].append(logits.detach())
        del logits
        if gates is None:
            new = written
        else:
            cand = None
            if gates.uses_nap:
                if cands is not None:
                    cand = cands[w]
                else:
                    with torch.no_grad():
                        prefix = [None] * N_LAYERS
                        prefix[NAP_LO] = (base["k12"][0][..., :s, :], base["k12"][1][..., :s, :])
                        for l in range(WRITE_LO, N_LAYERS):
                            prefix[l] = None if c[l] is None else (c[l][0].detach(), c[l][1].detach())
                        cand = core.nap(model, {"start": s, "h12": base["h12"][w]}, prefix, "damped")
                out["cands"].append(cand)
            new = {}
            for l in range(WRITE_LO, N_LAYERS):
                pair = []
                for i in (0, 1):
                    v, g = gates.commit(l, i, written[l][i], None if cand is None else cand[l][i])
                    pair.append(v)
                    if keep_stats is not None:     # tensors, so no GPU sync per commit; see keep_means
                        sm, n = keep_stats.get((l, i), (0.0, 0))
                        keep_stats[(l, i)] = (sm + g.detach().double().sum(), n + g.numel())
                new[l] = tuple(pair)
        for l in range(WRITE_LO, N_LAYERS):
            c[l] = new[l] if c[l] is None else (torch.cat([c[l][0], new[l][0]], dim=-2),
                                                torch.cat([c[l][1], new[l][1]], dim=-2))
    if tail:
        out["tail_logits"], _ = _read_up(model, base["tail_h13"], c, n_windows * WINDOW, "last")
    terms = [x for x in out["nll"] if x is not None]
    if terms:
        out["loss"] = torch.stack(terms).sum() / sum(out["count"][loss_from:])
    return out


def keep_means(keep_stats: dict) -> dict:
    """{"K": [15 means, layers 13..27], "V": [...]} from the sums `stream` accumulated."""
    return {name: [float(keep_stats[(l, i)][0]) / keep_stats[(l, i)][1] for l in range(WRITE_LO, N_LAYERS)]
            for i, name in enumerate("KV")}
