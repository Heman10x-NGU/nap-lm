"""Rung 2: tests for the gates and the streaming training forward (naplm/gates.py). Plain asserts; run on the GPU VM:

    python tests/test_gates.py

a. gates bypassed: logits identical to the base model (and control gates at initialisation are the identity)
b. constant gates keep = 1 - write reproduce rung1.nap_all at write 0, 0.25, 1.0 on development planted-fact items
c. gradients at initialisation reach the K and V gates of every layer 13..27, nap and control; the backbone has no
   requires_grad and its weights do not change over a few optimiser steps
d. directional finite differences of the loss with respect to the gate biases match autograd
e. the same seed gives the same first three training losses
f. with non-constant gates, the streaming forward equals a literal re-read: every window read through all 28 layers
   from its token ids against the gated cache, napped against that cache, and committed through the same gates
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

import json  # noqa: E402

import torch  # noqa: E402

import rung1  # noqa: E402
import rung2_train  # noqa: E402
from naplm import core, data  # noqa: E402
from naplm import gates as G  # noqa: E402
from naplm.core import N_LAYERS, WRITE_LO  # noqa: E402
from naplm.facts import WINDOW, make_item  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TOL_B = 5e-4        # nats; test b. Float32 rounding only: the gate blends keep*old + (1-keep)*cand where nap_all
                    # uses torch.lerp, and sigmoid(log 3) is 0.75 to within one float32 step. For scale, rung 1's
                    # batched and batch-1 float32 paths agreed to 7e-5 nats.
FD_EPS = 1e-2       # test d: central differences, each bias moved by +-FD_EPS (keep moves by about 5e-4)
FD_REL = 1e-2       # test d: |fd - autograd| <= FD_REL*|autograd| + FD_ROUND/FD_EPS
FD_ROUND = 1e-6     # an allowance for float32 rounding of the loss itself (a mean of ~750 terms near 3 nats)


def checksum(model) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode() + p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def ids_of(doc, model):
    return torch.as_tensor(doc, dtype=torch.long, device=model.device)[None]


def main():
    torch.manual_seed(0)
    rung2_train.deterministic()          # as in training (test e)
    model, _ = core.load_model()
    print(f"model {core.MODEL}@{core.MODEL_REVISION[:8]}  {model.dtype}  "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}  torch {torch.__version__}\n")
    dev8 = data.dev_prose_docs(8)
    scale = G.calibrate_scale(model, [d[: 4 * WINDOW] for d in dev8[2:4]], 4)
    test_a(model, dev8[0], scale)
    test_b(model)
    test_c(model, dev8[1][: 4 * WINDOW], scale)
    test_d(model, dev8[0][: 3 * WINDOW], scale)
    test_e(model)
    test_f(model, dev8[4], scale)
    print("ALL GATE TESTS PASSED")


def test_a(model, doc, scale):
    print("a. gates bypassed: the streaming forward is the untouched base model")
    ids = ids_of(doc, model)
    n = ids.shape[1] // WINDOW
    with torch.no_grad():
        ref, cache = [], None                        # the plain model, window by window through all 28 layers
        for w in range(n):
            lg, cache, _ = core.awake(model, ids[:, w * WINDOW : (w + 1) * WINDOW], cache)
            ref.append(lg)
        from transformers import DynamicCache        # the stock transformers model with its own cache
        dc, stock = DynamicCache(config=model.config), []
        for w in range(n):
            stock.append(model(input_ids=ids[:, w * WINDOW : (w + 1) * WINDOW], past_key_values=dc, use_cache=True).logits)
        base = G.base_pass(model, ids)
        out = G.stream(model, base, None, return_logits=True)
        ctl = G.stream(model, base, G.RescaleGates(scale).to(model.device), return_logits=True)
    d_ref = max((a - b).abs().max().item() for a, b in zip(out["logits"], ref))
    d_stock = max((a - b).abs().max().item() for a, b in zip(out["logits"], stock))
    d_ctl = max((a - b).abs().max().item() for a, b in zip(ctl["logits"], ref))
    nll_same = all(out["nll"][w].item() == base["nll"][w] for w in range(1, n))
    print(f"   {n} windows of {WINDOW} tokens; max |logit diff| bypass vs 28-layer windowed read = {d_ref:.3e}, "
          f"vs stock transformers cached forward = {d_stock:.3e}")
    print(f"   per-window summed loss of the bypass == base pass's, all windows 1..{n - 1}: {nll_same}")
    print(f"   control (rescale) gates at initialisation (factor exactly 1): max |logit diff| vs base = {d_ctl:.3e}")
    assert d_ref == 0.0 and d_stock == 0.0 and nll_same and d_ctl == 0.0
    print("   PASS (bit-identical)\n")


def test_b(model):
    print(f"b. constant gates keep = 1 - write reproduce rung1.nap_all (development items, validation seed 1); "
          f"tolerance {TOL_B} nats")
    cfg = json.loads((ROOT / "experiments" / "config.json").read_text(encoding="utf-8"))
    saved = {}
    p = ROOT / "results" / "dev" / "arms" / "items_seed1_t4fp32_b1.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            saved[r["item_id"]] = {(x["arm"], x["write"]): x["logp"] for x in r["rows"]}
    worst = 0.0
    dev = model.device
    for idx in range(3):
        item = make_item("validation", 1, idx, cfg["n_windows"], cfg["n_facts"], cfg["confusable"])
        with torch.no_grad():
            rb, cache, wins = rung1.base_pass(model, item)
            base = G.base_pass(model, torch.tensor(item.doc, device=dev)[None],
                               tail=torch.tensor(item.question, device=dev)[None], loss=False)
            mine_base = rung1.score(base["tail_logits"], item)
            assert mine_base["logp"] == rb["logp"] and mine_base["cand_logps"] == rb["cand_logps"]
            print(f"   {item.item_id}: base log p {rb['logp']:+.6f} (gates.base_pass identical: True)")
            for write in (0.0, 0.25, 1.0):
                ref = rung1.nap_all(model, item, cache, wins, write)
                o = G.stream(model, base, G.constant_nap_gates(torch.ones(G.SHAPE), write).to(dev), tail=True,
                             loss_from=base["n_windows"])
                mine = rung1.score(o["tail_logits"], item)
                d = abs(mine["logp"] - ref["logp"])
                dc = max(abs(a - b) for a, b in zip(mine["cand_logps"], ref["cand_logps"]))
                s = saved.get(item.item_id, {}).get(("nap_all" if write else "sanity_all_write0", write))
                print(f"      write {write:<4}  nap_all {ref['logp']:+.6f}  gated forward {mine['logp']:+.6f}  "
                      f"|diff| {d:.2e}  max |diff| over the 20 words {dc:.2e}"
                      + (f"   (rung-1 saved T4 fp32 batch-1 run: {s:+.6f})" if s is not None else ""))
                if write == 0.0:
                    assert mine["logp"] == ref["logp"] == rb["logp"], "write 0 must equal base exactly"
                    assert mine["cand_logps"] == ref["cand_logps"] == rb["cand_logps"]
                else:
                    assert d <= TOL_B and dc <= TOL_B
                    worst = max(worst, d, dc)
    print(f"   write 0: identical to nap_all and to base, bit for bit. writes 0.25 / 1.0: worst |diff| {worst:.2e}")
    print("   PASS\n")


def gate_grads(gates):
    """{(layer, 'K'/'V'): (|grad w1|, |grad w2|, |grad b|)}"""
    return {(WRITE_LO + j, kv): tuple(p.grad[j, i].norm().item() for p in (gates.w1, gates.w2, gates.b))
            for j in range(N_LAYERS - WRITE_LO) for i, kv in enumerate("KV")}


def test_c(model, doc, scale):
    print("c. gradients at initialisation; the backbone is frozen")
    n_req = sum(p.requires_grad for p in model.parameters())
    print(f"   backbone parameters with requires_grad: {n_req}")
    assert n_req == 0
    before = checksum(model)
    ids = ids_of(doc, model)
    base = G.base_pass(model, ids)
    for kind in ("nap", "control"):
        gates = G.make_gates(kind, scale).to(model.device)
        assert G.n_params(gates) == 92160
        out = G.stream(model, base, gates)
        out["loss"].backward()
        gg = gate_grads(gates)
        smallest = min(min(v) for v in gg.values())
        finite = all(torch.isfinite(p.grad).all() for p in gates.parameters())
        print(f"   {kind:<7} gates ({G.n_params(gates)} parameters), {ids.shape[1]}-token document, loss "
              f"{out['loss'].item():.4f}: smallest gradient norm over the 30 (layer, K/V) slices of w1, w2, b = "
              f"{smallest:.3e}; all finite: {finite}")
        print("      layer  |dK w1|     |dK w2|     |dK b|      |dV w1|     |dV w2|     |dV b|")
        for l in range(WRITE_LO, N_LAYERS):
            print(f"      {l:>5}  " + "  ".join(f"{x:.3e}" for x in gg[(l, 'K')] + gg[(l, 'V')]))
        assert smallest > 0 and finite
        opt = torch.optim.Adam(gates.parameters(), lr=1e-2)
        start = [p.detach().clone() for p in gates.parameters()]
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            G.stream(model, base, gates)["loss"].backward()
            opt.step()
        moved = all(not torch.equal(a, p) for a, p in zip(start, gates.parameters()))
        print(f"      after 3 Adam steps: every gate tensor changed: {moved}")
        assert moved
    after = checksum(model)
    no_grad = all(p.grad is None for p in model.parameters())
    print(f"   backbone sha256 before {before[:16]}  after {after[:16]}  identical: {before == after}; "
          f"no backbone parameter has a .grad: {no_grad}")
    assert before == after and no_grad
    print("   PASS\n")


def test_d(model, doc, scale):
    print(f"d. directional finite differences of the loss w.r.t. the gate biases, {len(doc)}-token document; "
          f"central, eps {FD_EPS}; pass if |fd - autograd| <= {FD_REL}*|autograd| + {FD_ROUND}/eps")
    ids = ids_of(doc, model)
    base = G.base_pass(model, ids)
    gen = torch.Generator().manual_seed(0)
    for kind in ("nap", "control"):
        gates = G.make_gates(kind, scale).to(model.device)
        out = G.stream(model, base, gates)
        out["loss"].backward()
        g = gates.b.grad.detach().clone()
        cands = out["cands"] if gates.uses_nap else None
        rad = (torch.randint(0, 2, g.shape, generator=gen) * 2 - 1).float().to(g.device)
        for name, v in (("sign(grad)", torch.sign(g)), ("random +-1", rad)):
            an = (g.double() * v.double()).sum().item()

            def loss_at(t, frozen=True):
                with torch.no_grad():
                    b0 = gates.b.detach().clone()
                    gates.b.add_(t * v)
                    lo = G.stream(model, base, gates, cands=cands if frozen else None)["loss"].item()
                    gates.b.copy_(b0)
                return lo

            fd = (loss_at(FD_EPS) - loss_at(-FD_EPS)) / (2 * FD_EPS)
            tol = FD_REL * abs(an) + FD_ROUND / FD_EPS
            msg = (f"   {kind:<7} {name:<10}: autograd {an:+.6e}  fd {fd:+.6e}  |diff| {abs(fd - an):.2e}  "
                   f"(rel {abs(fd - an) / abs(an):.2e}, allowed {tol:.2e})")
            if gates.uses_nap:   # the true derivative, candidates recomputed from the perturbed history
                fd_live = (loss_at(FD_EPS, False) - loss_at(-FD_EPS, False)) / (2 * FD_EPS)
                msg += (f"\n      {'':<19}with live candidates (the full derivative, not asserted) fd {fd_live:+.6e}: "
                        f"the stop-gradient leaves out {fd_live - an:+.3e} ({(fd_live - an) / fd_live:+.1%})")
            print(msg)
            assert abs(fd - an) <= tol
    print("   (nap gates: the finite differences reuse the candidates of the unperturbed run, i.e. they differentiate "
          "the objective autograd differentiates)")
    print("   PASS\n")


def test_e(model):
    print("e. determinism: the same seed gives the same first three training losses (nap and control, 2-window "
          "documents, one document per step)")
    scale = G.calibrate_scale(model, data.calibration_docs(2), 2)
    for kind in ("nap", "control"):
        runs = []
        for _ in range(2):
            gates = G.make_gates(kind, scale).to(model.device)
            opt = torch.optim.Adam(gates.parameters(), lr=3e-2)
            log = rung2_train.train(model, gates, opt, n_windows=2, seed=0, n_docs=3, accum=1, log=[])
            runs.append([(x["train_doc"], x["loss"]) for x in log])
        print(f"   {kind:<7} run 1: {[f'doc {d}: {l:.7f}' for d, l in runs[0]]}")
        print(f"   {kind:<7} run 2: {[f'doc {d}: {l:.7f}' for d, l in runs[1]]}")
        assert runs[0] == runs[1]
        assert len({l for _, l in runs[0]}) == 3
    print("   PASS (identical)\n")


@torch.no_grad()
def literal(model, ids, gates):
    """The streaming forward written out the slow way, sharing no code with gates.stream except gates.commit: each
    window is read from its token ids through all 28 layers (core.awake) against the cache built so far, napped
    against that same cache (core.nap; its layer 12 is never edited), and its entries at layers 13..27 replaced by
    gates.commit(old, cand). Returns the summed cross-entropy of every window (window 0 included)."""
    cache, nll = None, []
    for w in range(ids.shape[1] // WINDOW):
        sl = slice(w * WINDOW, (w + 1) * WINDOW)
        lg, cache, win = core.awake(model, ids[:, sl], cache, read="all")
        tgt = ids[0, sl.start + 1 : sl.stop + 1]
        nll.append(torch.nn.functional.cross_entropy(lg[0, : len(tgt)], tgt, reduction="sum").item())
        cand = core.nap(model, win, core.truncate(cache, sl.start), "damped") if gates.uses_nap else None
        new = list(cache)
        for l in range(WRITE_LO, N_LAYERS):
            pair = []
            for i in (0, 1):
                full = cache[l][i]
                v, _ = gates.commit(l, i, full[..., sl, :], None if cand is None else cand[l][i])
                pair.append(torch.cat([full[..., : sl.start, :], v], dim=-2))
            new[l] = tuple(pair)
        cache = new
    return nll


def perturbed(kind, scale, seed=0):
    """Gates far from initialisation, with a different gate value at every entry (seeded, CPU generator)."""
    gen = torch.Generator().manual_seed(seed)
    g = G.make_gates(kind, scale)
    with torch.no_grad():
        sd = (0.5, 0.5, 1.0) if kind == "nap" else (0.05, 0.05, 0.1)
        for p, s in zip((g.w1, g.w2, g.b), sd):
            p.add_(s * torch.randn(p.shape, generator=gen))
    return g


def test_f(model, doc, scale):
    print("f. non-constant gates: streaming forward (layer-13 shortcut) == literal 28-layer re-read, per window")
    ids = ids_of(doc, model)
    base = G.base_pass(model, ids)
    for kind in ("nap", "control"):
        gates = perturbed(kind, scale).to(model.device)
        ks = {}
        with torch.no_grad():
            out = G.stream(model, base, gates, loss_from=0, keep_stats=ks)
        mine = [x.item() for x in out["nll"]]
        ref = literal(model, ids, gates)
        d = max(abs(a - b) / c for a, b, c in zip(mine, ref, out["count"]))
        moved = (sum(mine[1:]) - sum(base["nll"][1:])) / sum(out["count"][1:])
        km = G.keep_means(ks)
        print(f"   {kind:<7} gates (mean gate value {sum(km['K'] + km['V']) / 30:.3f}): max |per-window mean loss "
              f"diff| = {d:.3e} nats  (for scale: these gates move the loss by {moved:+.4f} nats/token)")
        assert d <= 1e-5
    print("   PASS\n")


if __name__ == "__main__":
    main()
