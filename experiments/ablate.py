"""Development-only ablations of the no-training nap: where does napping on every window go wrong?

    python experiments/ablate.py --n 200 --seed 1 --dtype float16
    python experiments/ablate.py report --seed 1

Proposed by an outside review (Gemini 4 Neon, 2026-11-28) after the held-out rung-1 result, in which a nap on one
window helps recall of its fact (+0.073 nats) and a nap on every window hurts (-0.120 nats, almost all of it when
the asked-about fact sits in windows 5..7). Each configuration below changes one thing about the nap and asks
whether the every-window nap stops hurting:

  kv        which entries are rewritten: both, K only, V only
            (is the damage in the keys, i.e. in which token gets attended to, or in the values?)
  commit    which layers' entries are rewritten (default: every layer above the first looped one)
  prefix    "seq": each window is read and napped against the already-rewritten history (the real streaming use)
            "indep": every window is read and napped against the untouched history, then all are rewritten at once
            (does the damage come from naps compounding on naps?)
  bidir     during the nap only, tokens of the window may attend to later tokens of the same window
            (the nap as designed re-reads with the same left-to-right view, so it can add depth but no new context)
  lo, hi    which layers are re-run with two half-steps (default 12..15)
  edit      "nap": write the nap's candidate. Controls that use no information from the extra pass except sizes:
            "random" (old + noise with the norm of the nap's change, per vector), "renorm" (old direction, the
            candidate's length, per vector), "rescale" (old times one factor per layer). As in rung 1 (naplm/core.py).

Validation-split items unless --split test is given; the one held-out use is frozen in DESIGN.md, "Rung 1b".
Scored exactly as rung 1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from naplm import core  # noqa: E402
from naplm.facts import TEMPLATES, WINDOW, make_item  # noqa: E402

N = core.N_LAYERS
D = {"lo": 12, "hi": 16, "kv": "both", "commit": None, "prefix": "seq", "bidir": False, "write": 1.0, "edit": "nap"}
CONFIGS = {
    "default": {},                                           # must reproduce rung 1's nap_all and nap_fact
    "write0": {"write": 0.0},                                # must equal base
    "write0.25": {"write": 0.25},
    "K_only": {"kv": "K"}, "V_only": {"kv": "V"},
    "indep": {"prefix": "indep"}, "indep_K": {"prefix": "indep", "kv": "K"}, "indep_V": {"prefix": "indep", "kv": "V"},
    "commit13-15": {"commit": [13, 16]}, "commit16-19": {"commit": [16, 20]}, "commit20-23": {"commit": [20, 24]},
    "commit24-27": {"commit": [24, 28]}, "commit16-27": {"commit": [16, 28]}, "commit20-27": {"commit": [20, 28]},
    "bidir": {"bidir": True}, "bidir_V": {"bidir": True, "kv": "V"}, "bidir_indep": {"bidir": True, "prefix": "indep"},
    "bidir_write0.25": {"bidir": True, "write": 0.25},
    "nap4-7": {"lo": 4, "hi": 8}, "nap7-10": {"lo": 7, "hi": 11}, "nap8-11": {"lo": 8, "hi": 12},
    "nap16-19": {"lo": 16, "hi": 20}, "nap20-23": {"lo": 20, "hi": 24},
    # Second pass, added after reading the first 23 on seed 1 (the damage is in V and in layers 13..15; a nap at
    # layers 16..19 was the only every-window nap whose interval excluded zero). Run on fresh items, seed 2.
    "nap16-19_K": {"lo": 16, "hi": 20, "kv": "K"}, "nap16-19_V": {"lo": 16, "hi": 20, "kv": "V"},
    "nap16-19_indep": {"lo": 16, "hi": 20, "prefix": "indep"},
    "nap14-17": {"lo": 14, "hi": 18}, "nap18-21": {"lo": 18, "hi": 22},
    "K_commit16-27": {"kv": "K", "commit": [16, 28]},
    # Third pass, added after reading seed 2 (nap16-19 held up; nap14-17 and nap16-19_K were stronger there, but they
    # were first seen on seed 2, so they are leads until checked). Run on fresh items, seed 3.
    "nap14-17_K": {"lo": 14, "hi": 18, "kv": "K"}, "nap14-17_V": {"lo": 14, "hi": 18, "kv": "V"},
    "nap13-16": {"lo": 13, "hi": 17}, "nap15-18": {"lo": 15, "hi": 19},
    "nap14-17_random": {"lo": 14, "hi": 18, "edit": "random"}, "nap14-17_renorm": {"lo": 14, "hi": 18, "edit": "renorm"},
    "nap14-17_rescale": {"lo": 14, "hi": 18, "edit": "rescale"},
}
# The check on fresh validation items (seed 3). Stated before that run. Claims under test, all for a nap on every
# window, answer log-probability, lower bound of the 95% interval above zero:
#   1. "nap14-17" against the untouched model;  2. "nap16-19_K" against the untouched model;
#   3. "nap14-17" against each of "nap14-17_random", "nap14-17_renorm", "nap14-17_rescale" (the gain is not
#      reproduced by an edit of the same size that uses nothing else from the extra pass).
# The rest are for reading.
CONFIRM3 = ("default,nap16-19,nap14-17,nap16-19_K,nap14-17_random,nap14-17_renorm,nap14-17_rescale,nap14-17_K,"
            "nap14-17_V,nap13-16,nap15-18")
# The held-out run (--split test). Its plan, claims and sample sizes are frozen in DESIGN.md, "Rung 1b".
HELDOUT = "default,nap14-17,nap14-17_random,nap14-17_renorm,nap14-17_rescale,nap15-18"
# (the development run on template B, seed 6, used an earlier nine-variant version of this list)
# The check on fresh validation items (seed 2). Stated before that run: the claim under test is that "nap16-19",
# napping on every window, raises the answer log-probability (lower bound above zero); the rest are for reading.
CONFIRM = ("default,K_only,indep_K,commit16-27,nap16-19,nap16-19_K,nap16-19_V,nap16-19_indep,nap14-17,nap18-21,"
           "K_commit16-27")


def readout(model, h_last):
    if h_last.dtype == torch.float32:
        return model.lm_head(model.model.norm(h_last))
    return torch.nn.functional.linear(model.model.norm(h_last.float()).float(), model._head32)


def score(model, h_last, item) -> dict:
    from naplm.facts import word_ids
    logp = torch.log_softmax(readout(model, h_last)[0].double(), dim=-1)
    cands = logp[list(word_ids(item.template))].cpu().numpy()
    return {"logp": float(logp[item.answer]), "cand_logps": [round(float(x), 6) for x in cands],
            "acc": int(cands.argmax() == item.answer_index)}


@torch.no_grad()
def read_all(model, ids):
    """One ordinary forward of the whole text. Returns the final states, the cache, and hs[l] = state entering layer l."""
    layers = core.decoder_layers(model)
    h = model.model.embed_tokens(ids)
    ctx = core._context(model, h, 0)
    hs, cache = [], [None] * N
    for l in range(N):
        hs.append(h)
        h, _, cache[l] = core._call(layers[l], h, None, ctx)
    return h, cache, hs


@torch.no_grad()
def read_up(model, h, prefix, start, lo):
    """Read tokens from layer lo up against `prefix` (layers >= lo). Returns final states and what each layer wrote."""
    layers = core.decoder_layers(model)
    ctx = core._context(model, h, start)
    wrote = {}
    for l in range(lo, N):
        h, wrote[l], _ = core._call(layers[l], h, prefix[l], ctx)
    return h, wrote


@torch.no_grad()
def nap(model, h_lo, start, prefix, lo, hi, bidir):
    """As core.nap, with the looped layers lo..hi-1 and the mask as options. Candidates for layers lo+1..27."""
    layers = core.decoder_layers(model)
    ctx = core._context(model, h_lo, start)
    if bidir:   # the window's tokens see the whole window; nothing after the window exists yet
        n = h_lo.shape[1]
        ctx = {**ctx, "attention_mask": torch.ones(1, 1, n, start + n, dtype=torch.bool, device=h_lo.device)}
    h, cand = h_lo, {}
    for l in range(lo, N):
        y, written, _ = core._call(layers[l], h, prefix[l], ctx)
        if l < hi:
            m = h + 0.5 * (y - h)
            y2, _, _ = core._call(layers[l], m, prefix[l], ctx)
            y = m + 0.5 * (y2 - m)
        if l > lo:
            cand[l] = written
        h = y
    return cand


def blend(old, cand, cfg):
    """{layer: (K, V)} after the rewrite. Layers outside `commit`, and K or V if not selected, keep the old entry."""
    a, b = cfg["commit"] or [cfg["lo"] + 1, N]
    out = {}
    for l, (ok, ov) in old.items():
        if l in cand and a <= l < b:
            ck, cv = cand[l]
            out[l] = (torch.lerp(ok, ck, cfg["write"]) if cfg["kv"] in ("both", "K") else ok,
                      torch.lerp(ov, cv, cfg["write"]) if cfg["kv"] in ("both", "V") else ov)
        else:
            out[l] = (ok, ov)
    return out


def control(old, cand, cfg, seed):
    """The candidate to write: the nap's, or a control built from the old entries and the nap's sizes only."""
    if cfg["edit"] == "nap":
        return cand
    old = {l: old[l] for l in cand}
    if cfg["edit"] == "random":
        return core.random_edit(old, cand, seed)
    return {"renorm": core.renorm_edit, "rescale": core.rescale_edit}[cfg["edit"]](old, cand)


def cut(cache, a, b):
    """Positions [a, b) of every held layer; None where nothing is held or the slice is empty."""
    return [None if kv is None or b <= a else (kv[0][..., a:b, :], kv[1][..., a:b, :]) for kv in cache]


def append(cache, entries):
    out = list(cache)
    for l, (k, v) in entries.items():
        out[l] = (k, v) if out[l] is None else (torch.cat([out[l][0], k], dim=-2), torch.cat([out[l][1], v], dim=-2))
    return out


@torch.no_grad()
def nap_every_window(model, item, cache, hs, cfg):
    """Nap on every window in reading order, then answer. No edit touches layers <= lo, so hs[lo] and hs[lo+1]
    from the untouched run stay valid for every token."""
    lo, n = cfg["lo"], len(item.doc)
    c = [None] * N                                        # rewritten history, layers lo+1..27
    for s in range(0, n, WINDOW):
        e = s + WINDOW
        if cfg["prefix"] == "seq":                        # read and nap against the rewritten history
            _, old = read_up(model, hs[lo + 1][:, s:e], c, s, lo + 1)
            prefix = list(c)
        else:                                             # read and nap against the untouched history
            old = {l: (cache[l][0][..., s:e, :], cache[l][1][..., s:e, :]) for l in range(lo + 1, N)}
            prefix = cut(cache, 0, s)
        prefix[lo] = cut(cache, 0, s)[lo]                 # layer lo is never rewritten
        cand = nap(model, hs[lo][:, s:e], s, prefix, lo, cfg["hi"], cfg["bidir"])
        c = append(c, blend(old, control(old, cand, cfg, zlib.crc32(item.item_id.encode()) + s), cfg))
    h, _ = read_up(model, hs[lo + 1][:, n:], c, n, lo + 1)
    return score(model, h[:, -1], item)


@torch.no_grad()
def nap_one_window(model, item, cache, hs, cfg, w):
    """Nap on window w only, re-read everything after it against the rewritten cache, then answer."""
    lo, s, e = cfg["lo"], w * WINDOW, (w + 1) * WINDOW
    old = {l: (cache[l][0][..., s:e, :], cache[l][1][..., s:e, :]) for l in range(lo + 1, N)}
    cand = nap(model, hs[lo][:, s:e], s, cut(cache, 0, s), lo, cfg["hi"], cfg["bidir"])
    cand = control(old, cand, cfg, zlib.crc32(item.item_id.encode()) + s)
    c = append(cut([None] * (lo + 1) + cache[lo + 1:], 0, s), blend(old, cand, cfg))
    h, _ = read_up(model, hs[lo + 1][:, e:], c, e, lo + 1)
    return score(model, h[:, -1], item)


def items_path(args):
    """results/dev/ablate (validation split) or results/test/ablate (test split); template B files carry _B."""
    name = f"items_seed{args.seed}{'' if args.template == 'A' else '_' + args.template}{args.tag}.jsonl"
    return ROOT / "results" / ("dev" if args.split == "validation" else "test") / "ablate" / name


def run(args):
    model, _ = core.load_model(dtype=args.dtype)
    cfg0 = json.loads((ROOT / "experiments" / "config.json").read_text(encoding="utf-8"))
    names = list(CONFIGS) if args.configs == "all" else {"confirm": CONFIRM, "confirm3": CONFIRM3, "heldout": HELDOUT}.get(args.configs, args.configs).split(",")
    out = items_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    have = {json.loads(x)["item_id"] for x in open(out, encoding="utf-8")} if out.exists() else set()
    (out.parent / out.name.replace("items_", "run_").replace(".jsonl", ".json")).write_text(json.dumps(
        {"configs": {k: {**D, **CONFIGS[k]} for k in names}, "dtype": str(model.dtype), "n": args.n,
         "split": args.split, "template": args.template,
         "device": torch.cuda.get_device_name(0), "torch": torch.__version__}, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    for i in range(args.n):
        item = make_item(args.split, args.seed, i, cfg0["n_windows"], cfg0["n_facts"], cfg0["confusable"],
                         args.template)
        if item.item_id in have:
            continue
        ids = torch.tensor(item.doc + item.question, device=model.device)[None]
        h, cache, hs = read_all(model, ids)
        rows = [{"cfg": "base", "arm": "base", **score(model, h[:, -1], item)}]
        cache = cut(cache, 0, len(item.doc))
        for name in names:
            cfg = {**D, **CONFIGS[name]}
            rows.append({"cfg": name, "arm": "nap_all", **nap_every_window(model, item, cache, hs, cfg)})
            rows.append({"cfg": name, "arm": "nap_fact",
                         **nap_one_window(model, item, cache, hs, cfg, item.target_window)})
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps({**item.meta(), "rows": rows}) + "\n")
        if (i + 1) % 10 == 0:
            print(f"  item {i + 1}/{args.n}  elapsed {time.perf_counter() - t0:.0f}s", flush=True)


def report(args):
    sys.stdout.reconfigure(encoding="utf-8")
    recs = [json.loads(x) for x in open(items_path(args), encoding="utf-8")]
    tw = np.array([r["target_window"] for r in recs])

    def col(cfg, arm, f=lambda row, r: row["logp"]):
        return np.array([f(next(x for x in r["rows"] if x["cfg"] == cfg and x["arm"] == arm), r) for r in recs])

    def margin(row, r):
        lp, t = np.array(row["cand_logps"]), r["answer_index"]
        words = TEMPLATES[r.get("template", "A")]["words"]
        return lp[t] - max(lp[words.index(w)] for w in r["words"] if words.index(w) != t)

    b, bm, ba = col("base", "base"), col("base", "base", margin), col("base", "base", lambda row, r: row["acc"])
    kind = "development" if args.split == "validation" else "held-out"
    print(f"{len(recs)} {kind} items, template {args.template}. base: log p {b.mean():.3f}, accuracy {100 * ba.mean():.1f}%\n")
    print("Change against base, nats (95% paired bootstrap). 'early' = asked-about fact in windows 0..4, 'late' = 5..7.\n")
    print("| config | every window: answer | 95% CI | margin | accuracy (pp) | early | late | one window (the fact's): answer | 95% CI |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---|")
    for name in [c for c in CONFIGS if any(x["cfg"] == c for x in recs[0]["rows"])]:
        a, f = col(name, "nap_all"), col(name, "nap_fact")
        pa, pf = core.paired(b, a), core.paired(b, f)
        am = col(name, "nap_all", margin) - bm
        aa = col(name, "nap_all", lambda row, r: row["acc"]) - ba
        print(f"| {name} | {pa['mean']:+.4f} | [{pa['ci95'][0]:+.3f}, {pa['ci95'][1]:+.3f}] | {am.mean():+.3f} | "
              f"{100 * aa.mean():+.1f} | {(a - b)[tw <= 4].mean():+.3f} | {(a - b)[tw >= 5].mean():+.3f} | "
              f"{pf['mean']:+.4f} | [{pf['ci95'][0]:+.3f}, {pf['ci95'][1]:+.3f}] |")
    print()
    for x, y in [("nap14-17", "nap14-17_random"), ("nap14-17", "nap14-17_renorm"), ("nap14-17", "nap14-17_rescale"),
                 ("nap14-17", "nap16-19"), ("nap14-17", "default"), ("nap14-17", "nap14-17_K"),
                 ("nap15-18", "nap14-17")]:
        if all(any(r["cfg"] == c for r in recs[0]["rows"]) for c in (x, y)):
            for arm, label in [("nap_all", "every window"), ("nap_fact", "the fact's window")]:
                p = core.paired(col(y, arm), col(x, arm))
                print(f"{x} minus {y}, {label}: {p['mean']:+.4f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]")
    print()
    print("Accuracy among the 20 words, change against base in points (95% paired bootstrap):")
    for name in [c for c in CONFIGS if any(x["cfg"] == c for x in recs[0]["rows"])]:
        ps = [core.paired(ba, col(name, arm, lambda row, r: row["acc"])) for arm in ("nap_all", "nap_fact")]
        print(f"  {name}: every window {100 * ps[0]['mean']:+.1f} [{100 * ps[0]['ci95'][0]:+.1f}, {100 * ps[0]['ci95'][1]:+.1f}]"
              f"   the fact's window {100 * ps[1]['mean']:+.1f} [{100 * ps[1]['ci95'][0]:+.1f}, {100 * ps[1]['ci95'][1]:+.1f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="run", choices=["run", "report"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--tag", default="")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--template", default="A", choices=list(TEMPLATES))
    args = ap.parse_args()
    report(args) if args.mode == "report" else run(args)


if __name__ == "__main__":
    main()
