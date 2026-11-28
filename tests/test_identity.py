"""Rung 0: identity tests for the nap mechanism. Plain asserts; run with the project's python:

    python tests/test_identity.py

Real text: the first 2,048 tokens of the WikiText validation split, read in eight 256-token windows.
"""

import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from naplm import core  # noqa: E402
from naplm.core import N_LAYERS, WRITE_LO  # noqa: E402
from naplm.facts import WINDOW, wikitext_ids  # noqa: E402

N_WIN = 8
NAPPED = 3          # window napped in tests b-e
WRITES = (0.05, 0.25, 1.0)
LOGIT_TOL = 1e-3    # see test a: float32 kernels on different shapes/paths, not a mechanism difference


def clone_cache(cache):
    return [None if kv is None else (kv[0].clone(), kv[1].clone()) for kv in cache]


def versions(cache):
    return [None if kv is None else (kv[0]._version, kv[1]._version) for kv in cache]


def same_cache(a, b) -> bool:
    return all((x is None and y is None) or (torch.equal(x[0], y[0]) and torch.equal(x[1], y[1])) for x, y in zip(a, b))


def max_diff(a, b) -> float:
    return (a - b).abs().max().item()


def read_windows(model, ids, cache, first, last):
    """Awake-read windows first..last (inclusive) on top of `cache`. Returns per-window logits and windows."""
    logits, wins = [], []
    for w in range(first, last + 1):
        lg, cache, win = core.awake(model, ids[:, w * WINDOW : (w + 1) * WINDOW], cache)
        logits.append(lg)
        wins.append(win)
    return logits, cache, wins


def main():
    torch.manual_seed(0)
    model, tok = core.load_model()
    ids = torch.tensor(wikitext_ids("validation")[: N_WIN * WINDOW], device=model.device)[None]
    print(f"model {core.MODEL}@{core.MODEL_REVISION[:8]}  {model.dtype}  attn={model.config._attn_implementation}  "
          f"text: {ids.shape[1]} tokens of WikiText validation, {N_WIN} windows of {WINDOW}\n")
    identity(model, ids)
    gc.collect()
    torch.cuda.empty_cache()
    speed(model, ids)
    print("ALL IDENTITY TESTS PASSED")


def identity(model, ids):
    # ------------------------------------------------------------------ a
    print("a. chunked awake decoding with the cache == one cache-free forward")
    base_logits, cache, wins = read_windows(model, ids, None, 0, N_WIN - 1)
    with torch.no_grad():
        ref_h = model.model(input_ids=ids, use_cache=False).last_hidden_state
        worst, top_same = 0.0, True
        for w in range(N_WIN):
            ref = model.lm_head(ref_h[:, w * WINDOW : (w + 1) * WINDOW])
            worst = max(worst, max_diff(ref, base_logits[w]))
            top_same &= bool((ref.argmax(-1) == base_logits[w].argmax(-1)).all())
        # the same, against the stock transformers DynamicCache read in the same 256-token windows
        from transformers import DynamicCache
        dc = DynamicCache(config=model.config)
        worst_dc, top_dc = 0.0, True
        for w in range(N_WIN):
            out = model(input_ids=ids[:, w * WINDOW : (w + 1) * WINDOW], past_key_values=dc, use_cache=True)
            worst_dc = max(worst_dc, max_diff(out.logits, base_logits[w]))
            top_dc &= bool((out.logits.argmax(-1) == base_logits[w].argmax(-1)).all())
        kv_dc = max(max(max_diff(dc.layers[l].keys, cache[l][0]), max_diff(dc.layers[l].values, cache[l][1]))
                    for l in range(N_LAYERS))
        kv_scale = max(cache[l][0].abs().max().item() for l in range(N_LAYERS))
        del dc, out
    print(f"   vs cache-free forward:        max |logit diff| = {worst:.3e}   top token identical at all "
          f"{N_WIN * WINDOW} positions: {top_same}")
    print(f"   vs stock DynamicCache, chunked: max |logit diff| = {worst_dc:.3e}   top token identical: {top_dc}   "
          f"max |K/V diff| over all 28 layers = {kv_dc:.3e} (largest |K| entry is {kv_scale:.0f})")
    assert worst < LOGIT_TOL and top_same
    assert worst_dc == 0.0 and top_dc and kv_dc == 0.0, "awake must be bit-identical to the stock cached forward"
    print("   PASS (bit-identical to the stock cached forward; within float32 tolerance of the cache-free forward)\n")

    s, e = NAPPED * WINDOW, (NAPPED + 1) * WINDOW
    sl = slice(s, e)
    full_clone = clone_cache(cache)
    full_versions = versions(cache)
    prefix = core.truncate(cache, s)
    upto = core.truncate(cache, e)               # the cache as it stands when window NAPPED is finished
    old = core.window_entries(cache, sl)
    win = wins[NAPPED]

    # ------------------------------------------------------------------ b
    print(f"b. nap with the plain writer reproduces the stored entries (window {NAPPED}, positions {s}..{e - 1})")
    calls0 = core.stats["block_calls"]
    cand_plain = core.nap(model, win, prefix, "plain")
    calls_plain = core.stats["block_calls"] - calls0
    d_plain = max(max_diff(cand_plain[l][i], old[l][i]) for l in range(WRITE_LO, N_LAYERS) for i in (0, 1))
    print(f"   max |cand - stored| over layers 13..27, K and V = {d_plain:.3e}   (block calls: {calls_plain})")
    assert d_plain == 0.0, "plain nap must reproduce the stored entries exactly"
    for write in WRITES:
        later, _, _ = read_windows(model, ids, core.commit(upto, sl, cand_plain, write), NAPPED + 1, N_WIN - 1)
        d = max(max_diff(a, b) for a, b in zip(later, base_logits[NAPPED + 1 :]))
        print(f"   write={write:<4}: max |logit diff| on windows {NAPPED + 1}..{N_WIN - 1} vs no nap = {d:.3e}")
        assert d == 0.0
    print("   PASS (exact)\n")

    # ------------------------------------------------------------------ c
    print("c. damped nap: prefix read-only, layers 0..12 untouched, layers 13..27 change")
    prefix_ids = [None if kv is None else (id(kv[0]), id(kv[1])) for kv in prefix]
    prefix_clone = clone_cache(prefix)
    calls0 = core.stats["block_calls"]
    cand = core.nap(model, win, prefix, "damped")
    calls_damped = core.stats["block_calls"] - calls0
    calls0 = core.stats["block_calls"]
    cand_und = core.nap(model, win, prefix, "undamped")
    calls_undamped = core.stats["block_calls"] - calls0
    assert [None if kv is None else (id(kv[0]), id(kv[1])) for kv in prefix] == prefix_ids
    assert same_cache(prefix, prefix_clone) and same_cache(cache, full_clone) and versions(cache) == full_versions
    print(f"   prefix list holds the same tensor objects, equal to clones taken before, version counters unchanged: True")
    print(f"   block calls per nap: damped {calls_damped}, undamped {calls_undamped}, plain {calls_plain}  "
          f"(design: {core.nap_block_calls('damped')} / {core.nap_block_calls('undamped')} / "
          f"{core.nap_block_calls('plain')})")
    assert calls_damped == calls_undamped == 20 and calls_plain == 16
    for write in WRITES:
        new = core.commit(upto, sl, cand, write)
        for l in range(N_LAYERS):
            for i in (0, 1):
                outside = torch.equal(new[l][i][..., :s, :], upto[l][i][..., :s, :])
                assert outside, f"layer {l}: positions before the window changed"
                if l < WRITE_LO:
                    assert torch.equal(new[l][i], upto[l][i]), f"layer {l} changed"
                else:
                    assert not torch.equal(new[l][i][..., sl, :], upto[l][i][..., sl, :]), f"layer {l} did not change"
    print("   after commit (every write): layers 0..12 bit-identical; positions before the window bit-identical at all "
          "layers; every layer 13..27 changed")
    print("   relative change |cand-old|/|old| (Frobenius over the window), damped | undamped:")
    print("   layer      K        V    |     K        V")
    for l in range(WRITE_LO, N_LAYERS):
        r = [(cand[l][i] - old[l][i]).norm().item() / old[l][i].norm().item() for i in (0, 1)]
        u = [(cand_und[l][i] - old[l][i]).norm().item() / old[l][i].norm().item() for i in (0, 1)]
        print(f"   {l:>5}  {r[0]:.4f}   {r[1]:.4f}  |  {u[0]:.4f}   {u[1]:.4f}")
        assert r[0] > 0 and r[1] > 0
    print("   PASS\n")

    # ------------------------------------------------------------------ d
    print("d. commit: write=0 is exactly the input; the input is never mutated")
    upto_clone, upto_versions = clone_cache(upto), versions(upto)
    assert same_cache(core.commit(upto, sl, cand, 0.0), upto)
    for write in (0.0,) + WRITES:
        core.commit(upto, sl, cand, write)
        core.commit(upto, sl, core.random_edit(old, cand, seed=1), write)
        core.commit(upto, sl, core.rescale_edit(old, cand), write)
    assert same_cache(upto, upto_clone) and versions(upto) == upto_versions
    print("   commit(write=0) == input, bit for bit, all 28 layers: True")
    print("   input equal to its clone and version counters unchanged after commits at write 0, 0.05, 0.25, 1 "
          "(nap, random, rescale candidates): True")
    print("   PASS\n")

    # ------------------------------------------------------------------ e
    print("e. random control: change norm equals the nap's per token, head and layer, for K and V")
    rnd = core.random_edit(old, cand, seed=1)
    rnd2 = core.random_edit(old, cand, seed=1)
    assert all(torch.equal(rnd[l][i], rnd2[l][i]) for l in rnd for i in (0, 1)), "random edit not reproducible"
    n_nap, n_rnd = core.edit_norms(old, cand), core.edit_norms(old, rnd)
    worst = max(((a - b).abs() / b.clamp_min(1e-12)).max().item()
                for l in n_nap for a, b in zip(n_rnd[l], n_nap[l]))
    print(f"   candidate level: max relative mismatch |rand-old| vs |cand-old| = {worst:.3e}")
    assert worst < 1e-4
    for write in WRITES:
        cn = core.window_entries(core.commit(upto, sl, cand, write), sl)
        cr = core.window_entries(core.commit(upto, sl, rnd, write), sl)
        a, b = core.edit_norms(old, cr), core.edit_norms(old, cn)
        w_ = max(((x - y).abs() / y.clamp_min(1e-12)).max().item() for l in a for x, y in zip(a[l], b[l]))
        cos = max(torch.nn.functional.cosine_similarity((cr[l][i] - old[l][i]).flatten(),
                                                        (cn[l][i] - old[l][i]).flatten(), dim=0).abs().item()
                  for l in cr for i in (0, 1))
        print(f"   after commit write={write:<4}: max relative mismatch of the committed change = {w_:.3e}   "
              f"(max |cosine| between random and nap change, per layer: {cos:.3f})")
        assert w_ < 1e-3
    resc = core.rescale_edit(old, cand)
    rmax = max(abs((resc[l][i].norm(dim=-1) / old[l][i].norm(dim=-1)).mean().item()
                   - (cand[l][i].norm(dim=-1) / old[l][i].norm(dim=-1)).mean().item()) for l in resc for i in (0, 1))
    print(f"   rescale control: max |mean ratio(rescale) - mean ratio(nap)| over layers, K and V = {rmax:.3e}")
    assert rmax < 1e-5
    print("   PASS\n")

    # ------------------------------------------------------------------ g (used by the experiments)
    print("g. starting later windows at layer 13 from the stored state equals a full 28-layer read of the edited cache")
    edited = core.commit(upto, sl, cand, 1.0)
    full_logits, _, _ = read_windows(model, ids, edited, NAPPED + 1, N_WIN - 1)
    c_up, worst = edited, 0.0
    for w in range(NAPPED + 1, N_WIN):
        lg, c_up, _ = core.awake(model, None, c_up, lo=WRITE_LO, h=wins[w]["h13"])
        worst = max(worst, max_diff(lg, full_logits[w - NAPPED - 1]))
    moved = max(max_diff(a, b) for a, b in zip(full_logits, base_logits[NAPPED + 1 :]))
    print(f"   max |logit diff| shortcut vs full = {worst:.3e}   (for scale: the edit itself moves these logits by up "
          f"to {moved:.3e})")
    assert worst == 0.0
    print("   PASS (exact)\n")


def speed(model, ids):
    # ------------------------------------------------------------------ f
    print("f. speed and peak GPU memory (GTX 1660 Ti, float32), nothing else held on the GPU")

    def timed(fn, reps=3):
        fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(reps):
            out = fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps, torch.cuda.max_memory_allocated() / 2**30, out

    def decode_all():
        c, wins = None, []
        for w in range(N_WIN):
            _, c, win = core.awake(model, ids[:, w * WINDOW : (w + 1) * WINDOW], c, read="last")
            wins.append(win)
        return c, wins

    weights = torch.cuda.memory_allocated() / 2**30
    t_dec, m_dec, (c, wins) = timed(decode_all)
    last = N_WIN - 1
    pre = core.truncate(c, last * WINDOW)
    t_nap, m_nap, _ = timed(lambda: core.nap(model, wins[last], pre, "damped"))
    t_up, m_up, _ = timed(lambda: core.awake(model, None, pre, lo=WRITE_LO, h=wins[last]["h13"], read="last"))
    print(f"   allocated before timing (weights + the 2,048-token text): {weights:.2f} GiB")
    print(f"   awake decoding of {N_WIN * WINDOW} tokens in {WINDOW}-token windows: {t_dec:.2f} s  "
          f"({N_WIN * WINDOW / t_dec:.0f} tokens/s)  peak {m_dec:.2f} GiB")
    print(f"   one damped nap on one {WINDOW}-token window with a {last * WINDOW}-token prefix: {t_nap:.3f} s  "
          f"({WINDOW / t_nap:.0f} tokens/s, 20 block calls)  peak {m_nap:.2f} GiB (cache of 2,048 tokens held)")
    print(f"   one awake window at layers 13..27 only (15 block calls), same prefix: {t_up:.3f} s  peak {m_up:.2f} GiB")
    print("   (reported, not asserted)\n")


if __name__ == "__main__":
    main()
