"""Rung 1: planted-fact recall with no training (DESIGN.md, "Rung 1").

    # difficulty grid, base arm only, development items
    python experiments/rung1.py grid --n 100 --seed 0

    # all arms on development items, with a frozen config
    python experiments/rung1.py arms --config experiments/config.json --split validation --n 200 --seed 1

    # held-out run (done once, by hand, after the config is committed)
    python experiments/rung1.py arms --config experiments/config.json --split test --n 1000 --seed S

Streaming order per item, for every arm:
    read windows 0..b awake (b = the napped window) -> nap on b -> commit -> read windows b+1..N-1 and the question
    against the edited cache.
All arms of one item share the base run up to their napped window (the cache for positions before b is literally
the base cache). After a commit, layers 0..12 are unchanged, so for every later token the state entering layer 13
is exactly the base run's (tests/test_identity.py, test g, checks this bit for bit); later windows are therefore
read from layer 13 up, against the edited entries. Every arm row is run alone (batch 1) so that the sanity arms can
be compared with the base arm exactly.

Per-item results are appended to <results>/<split dir>/arms/items.jsonl (one JSON line per item); a rerun skips
items already there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from naplm import core  # noqa: E402
from naplm.core import WRITE_LO  # noqa: E402
from naplm.facts import WINDOW, WORDS, make_item, word_ids  # noqa: E402

RESULTS = ROOT / "results"
SPLIT_DIR = {"validation": "dev", "test": "test"}
GRID = [  # (n_windows, n_facts): every setting that keeps two fact-free windows with one fact per window
    (4, 1), (4, 2), (8, 2), (8, 4), (8, 6),
]


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def score(logits, item) -> dict:
    """logits [1, V] at the last question position."""
    logp = torch.log_softmax(logits[0].double(), dim=-1)
    cands = logp[list(word_ids())].cpu().numpy()
    return {"logp": float(logp[item.answer]), "cand_logps": [round(float(x), 6) for x in cands],
            "acc": int(cands.argmax() == item.answer_index), "top1": int(logp.argmax().item() == item.answer)}


def base_pass(model, item):
    """Read the document window by window, then the question. Returns (score, cache, windows) where windows[w] is
    the awake window dict of window w and windows[-1] that of the question."""
    dev = model.device
    doc = torch.tensor(item.doc, device=dev)[None]
    cache, wins = None, []
    for w in range(len(item.doc) // WINDOW):
        _, cache, win = core.awake(model, doc[:, w * WINDOW : (w + 1) * WINDOW], cache, read=None)
        wins.append(win)
    lg, _, qwin = core.awake(model, torch.tensor(item.question, device=dev)[None], cache, read="last")
    wins.append(qwin)
    return score(lg, item), cache, wins


def suffix(model, item, edited, wins, b):
    """Read windows b+1..N-1 and the question from layer 13 up against the edited cache; score the answer."""
    c = edited
    for win in wins[b + 1 : -1]:
        _, c, _ = core.awake(model, None, c, lo=WRITE_LO, h=win["h13"], read=None)
    lg, _, _ = core.awake(model, None, c, lo=WRITE_LO, h=wins[-1]["h13"], read="last")
    return score(lg, item)


def item_seed(item_id: str) -> int:
    return int.from_bytes(hashlib.sha1(f"{item_id}/random".encode()).digest()[:4], "little")


def nap_all(model, item, cache, wins, write) -> dict:
    """The real use: nap on every window as soon as it is finished, in order, then answer.
    No edit ever touches layers 0..12, so each window's h12 and h13 are the base run's; each window is read from
    layer 13 up against the already-edited history, napped against that same history, and committed."""
    c = [None] * core.N_LAYERS
    for w, win in enumerate(wins[:-1]):
        sl = slice(w * WINDOW, (w + 1) * WINDOW)
        _, c, _ = core.awake(model, None, c, lo=WRITE_LO, h=win["h13"], read=None)
        prefix = core.truncate(c, sl.start)
        prefix[core.NAP_LO] = core.truncate(cache, sl.start)[core.NAP_LO]     # layer 12 is never edited
        c = core.commit(c, sl, core.nap(model, win, prefix, "damped"), write)
    lg, _, _ = core.awake(model, None, c, lo=WRITE_LO, h=wins[-1]["h13"], read="last")
    return score(lg, item)


# ----------------------------------------------------------------------------- batched path (large GPUs)
# Same arms, same streaming order, same numbers up to float rounding. Differences from run_item, all for speed:
#   - the document and the question are read in one forward instead of window by window (causal, so equivalent);
#   - every arm that edits the same window is one row of a single batched read of the rest of the document;
#   - nap_all runs its write values as rows of one batch.
# Because batch shape changes float rounding, the sanity arms equal base to rounding here, not bit for bit.
# The bit-exact proofs are the batch-1 path and tests/.

def _rows(caches):
    """Stack per-arm caches (each batch 1) into one cache with a row per arm. Only layers 13..27 are needed."""
    return [None if l < WRITE_LO else (torch.cat([c[l][0] for c in caches]), torch.cat([c[l][1] for c in caches]))
            for l in range(core.N_LAYERS)]


def base_pass_batched(model, item):
    dev = model.device
    ids = torch.tensor(item.doc + item.question, device=dev)[None]
    lg, cache, win = core.awake(model, ids, None, read="last")
    n = len(item.doc)
    cuts = list(range(0, n + 1, WINDOW)) + [ids.shape[1]]
    wins = [{"start": a, "end": b, "h12": win["h12"][:, a:b], "h13": win["h13"][:, a:b]}
            for a, b in zip(cuts[:-1], cuts[1:])]
    return score(lg, item), core.truncate(cache, n), wins, win["h13"]


def run_item_batched(model, item, writes, arms, sanity=True, control_writes=None, max_rows=8) -> dict:
    t0 = time.perf_counter()
    base, cache, wins, h13_all = base_pass_batched(model, item)
    _sync()
    rows = [{"arm": "base", "write": 0.0, **base, "seconds": time.perf_counter() - t0}]
    cw = control_writes or writes
    edit_size = {}

    def branch(b, plan):
        t = time.perf_counter()
        sl = slice(b * WINDOW, (b + 1) * WINDOW)
        prefix, upto = core.truncate(cache, sl.start), core.truncate(cache, sl.stop)
        old = core.window_entries(cache, sl)
        cands = {}
        for name in sorted({p[2] for p in plan}, key=lambda n: {"damped": 0, "undamped": 1, "plain": 2}.get(n, 3)):
            if name in ("damped", "undamped", "plain"):
                cands[name] = core.nap(model, wins[b], prefix, name)
            else:
                damped = cands.get("damped") or core.nap(model, wins[b], prefix, "damped")
                cands[name] = (core.random_edit(old, damped, item_seed(item.item_id)) if name == "random"
                               else getattr(core, f"{name}_edit")(old, damped))
            edit_size[f"{name}@{b}"] = [
                float(np.mean([(cands[name][l][i].float() - old[l][i].float()).norm().item()
                               / old[l][i].float().norm().item() for l in range(WRITE_LO, core.N_LAYERS)]))
                for i in (0, 1)]
        scores = []
        for i0 in range(0, len(plan), max_rows):          # at most max_rows arms per batched read
            part = plan[i0 : i0 + max_rows]
            c = _rows([core.commit(upto, sl, cands[name], w) for _, w, name in part])
            lg, _, _ = core.awake(model, None, c, lo=WRITE_LO, h=h13_all[:, sl.stop:].expand(len(part), -1, -1),
                                  read="last")
            scores += [score(lg[i : i + 1], item) for i in range(len(part))]
            del c, lg
        _sync()
        dt = (time.perf_counter() - t) / len(plan)
        for (arm, w, _), sc in zip(plan, scores):
            rows.append({"arm": arm, "write": w, **sc, "seconds": dt})

    tw, ow, dw = item.target_window, item.other_window, distractor_window(item)
    at_target = [("nap_fact", "damped"), ("random", "random"), ("rescale", "rescale"), ("renorm", "renorm"),
                 ("nap_fact_undamped", "undamped")]
    plan_t = [(a, w, c) for a, c in at_target if a in arms for w in (writes if a == "nap_fact" else cw)]
    if sanity:
        plan_t += [("sanity_plain", 1.0, "plain"), ("sanity_write0", 0.0, "damped")]
    if plan_t:
        branch(tw, plan_t)
    if "nap_other" in arms:
        branch(ow, [("nap_other", w, "damped") for w in cw])
    if "nap_distractor" in arms:
        branch(dw, [("nap_distractor", w, "damped") for w in cw])
    if "nap_all" in arms:
        t = time.perf_counter()
        plan = [("nap_all", w) for w in cw] + ([("sanity_all_write0", 0.0)] if sanity else [])
        R = len(plan)
        wr = torch.tensor([w for _, w in plan], device=model.device)[:, None, None, None]
        c = [None] * core.N_LAYERS
        for w, win in enumerate(wins[:-1]):
            sl = slice(w * WINDOW, (w + 1) * WINDOW)
            _, c, _ = core.awake(model, None, c, lo=WRITE_LO, h=win["h13"].expand(R, -1, -1), read=None)
            prefix = core.truncate(c, sl.start)
            k12, v12 = core.truncate(cache, sl.start)[core.NAP_LO]
            prefix[core.NAP_LO] = (k12.expand(R, -1, -1, -1), v12.expand(R, -1, -1, -1))
            cand = core.nap(model, {"start": sl.start, "h12": win["h12"].expand(R, -1, -1)}, prefix, "damped")
            c = core.commit(c, sl, cand, wr)
        lg, _, _ = core.awake(model, None, c, lo=WRITE_LO, h=wins[-1]["h13"].expand(R, -1, -1), read="last")
        _sync()
        dt = (time.perf_counter() - t) / R
        for i, (arm, w) in enumerate(plan):
            rows.append({"arm": arm, "write": w, **score(lg[i : i + 1], item), "seconds": dt})
    return {**item.meta(), "distractor_window": dw, "rows": rows, "nap_seconds": {},
            "edit_size_rel_KV": edit_size, "total_seconds": time.perf_counter() - t0}


def run_item(model, item, writes, arms, sanity=True, control_writes=None) -> dict:
    t0 = time.perf_counter()
    base, cache, wins = base_pass(model, item)
    _sync()
    rows = [{"arm": "base", "write": 0.0, **base, "seconds": time.perf_counter() - t0}]
    nap_seconds, edit_size = {}, {}

    def branch(b, plan):
        """plan: list of (arm, write, candidate-name); candidates are built once per branch."""
        sl = slice(b * WINDOW, (b + 1) * WINDOW)
        prefix, upto = core.truncate(cache, sl.start), core.truncate(cache, sl.stop)
        old = core.window_entries(cache, sl)
        cands = {}
        for _, _, name in plan:
            if name in cands:
                continue
            t = time.perf_counter()
            if name in ("damped", "undamped", "plain"):
                cands[name] = core.nap(model, wins[b], prefix, name)
            elif name == "random":
                cands[name] = core.random_edit(old, cands.get("damped") or core.nap(model, wins[b], prefix, "damped"),
                                               item_seed(item.item_id))
            elif name == "rescale":
                cands[name] = core.rescale_edit(old, cands.get("damped") or core.nap(model, wins[b], prefix, "damped"))
            elif name == "renorm":
                cands[name] = core.renorm_edit(old, cands.get("damped") or core.nap(model, wins[b], prefix, "damped"))
            _sync()
            nap_seconds[f"{name}@{b}"] = time.perf_counter() - t
            edit_size[f"{name}@{b}"] = [
                float(np.mean([(cands[name][l][i] - old[l][i]).norm().item() / old[l][i].norm().item()
                               for l in range(WRITE_LO, core.N_LAYERS)])) for i in (0, 1)]
        for arm, write, name in plan:
            t = time.perf_counter()
            r = suffix(model, item, core.commit(upto, sl, cands[name], write), wins, b)
            _sync()
            rows.append({"arm": arm, "write": write, **r, "seconds": time.perf_counter() - t})

    tw, ow = item.target_window, item.other_window
    at_target = [("nap_fact", "damped"), ("random", "random"), ("rescale", "rescale"), ("renorm", "renorm"),
                 ("nap_fact_undamped", "undamped")]
    cw = control_writes or writes      # nap_fact runs at every write; the other arms at control_writes
    plan_t = [(a, w, c) for a, c in at_target if a in arms for w in (writes if a == "nap_fact" else cw)]
    if sanity:
        plan_t += [("sanity_plain", 1.0, "plain"), ("sanity_write0", 0.0, "damped")]
    # the damped candidate must exist before random / rescale are built from it
    plan_t.sort(key=lambda r: {"damped": 0, "undamped": 1, "plain": 2}.get(r[2], 3))
    branch(tw, plan_t)
    if "nap_other" in arms:
        branch(ow, [("nap_other", w, "damped") for w in cw])
    dw = distractor_window(item)
    if "nap_distractor" in arms:
        branch(dw, [("nap_distractor", w, "damped") for w in cw])
    if "nap_all" in arms:
        for arm, ws in (("nap_all", cw), ("sanity_all_write0", (0.0,) if sanity else ())):
            for w in ws:
                t = time.perf_counter()
                r = nap_all(model, item, cache, wins, w)
                _sync()
                rows.append({"arm": arm, "write": w, **r, "seconds": time.perf_counter() - t})
    return {**item.meta(), "distractor_window": dw, "rows": rows, "nap_seconds": nap_seconds,
            "edit_size_rel_KV": edit_size, "total_seconds": time.perf_counter() - t0}


def distractor_window(item) -> int:
    """For the optional diagnostic arm nap_distractor: the window of a DIFFERENT planted fact, the nearest one after
    the target's window, else the nearest before. Not one of the brief's arms; never run unless asked for."""
    tw = item.target_window
    others = [w for w in item.fact_windows if w != tw]
    after = sorted(w for w in others if w > tw)
    return after[0] if after else max(others)


def done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["item_id"] for line in f if line.strip()}


def run(model, out: Path, split, seed, n, cfg, arms, writes, sanity, start=0, batched=False, **kw):
    out.parent.mkdir(parents=True, exist_ok=True)
    have = done_ids(out)
    t_all, k = time.perf_counter(), 0
    for i in range(start, start + n):
        item = make_item(split, seed, i, cfg["n_windows"], cfg["n_facts"], cfg["confusable"])
        if item.item_id in have:
            continue
        rec = (run_item_batched if batched else run_item)(model, item, writes, arms, sanity,
                                                          cfg.get("control_writes"), **kw)
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        k += 1
        if k % 10 == 0 or i == start + n - 1:
            b = rec["rows"][0]
            print(f"  {out.parent.name}/{out.name} item {i + 1}/{start + n}  {rec['total_seconds']:.1f}s/item  "
                  f"(elapsed {time.perf_counter() - t_all:.0f}s)  last base acc {b['acc']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["grid", "arms"])
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="first item index")
    ap.add_argument("--config", type=Path, help="frozen config JSON (required for arms)")
    ap.add_argument("--arms", default="all", help="comma list, or 'all'")
    ap.add_argument("--no-sanity", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the output file (diagnostic runs)")
    ap.add_argument("--batched", action="store_true", help="batch the arms of each item (large GPUs)")
    ap.add_argument("--dtype", default=None, help="float32 (default) or float16")
    ap.add_argument("--max-rows", type=int, default=8, help="arms per batched read (with --batched)")
    args = ap.parse_args()

    model, _ = core.load_model(dtype=args.dtype)
    split_dir = RESULTS / SPLIT_DIR[args.split]
    if args.mode == "grid":
        if args.split != "validation":
            raise SystemExit("the difficulty grid uses development items only")
        for nw, nf in GRID:
            for conf in (False, True):
                cfg = {"n_windows": nw, "n_facts": nf, "confusable": conf}
                out = split_dir / "grid" / f"nw{nw}_nf{nf}_{'conf' if conf else 'plain'}_seed{args.seed}.jsonl"
                print(f"grid {cfg}", flush=True)
                run(model, out, args.split, args.seed, args.n, cfg, arms=(), writes=(), sanity=False,
                    start=args.start)
        return

    if args.config is None:
        raise SystemExit("arms mode needs --config (a frozen config file)")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    all_arms = ("nap_fact", "nap_other", "nap_distractor", "random", "rescale", "renorm", "nap_fact_undamped",
                "nap_all")
    arms = all_arms if args.arms == "all" else tuple(a for a in args.arms.split(",") if a)
    assert set(arms) <= set(all_arms), arms
    writes = tuple(cfg["writes"])
    out = split_dir / "arms" / f"items_seed{args.seed}{args.tag}.jsonl"
    meta = {"config": cfg, "split": args.split, "seed": args.seed, "arms": arms, "words": WORDS,
            "model": core.MODEL, "revision": core.MODEL_REVISION, "window": WINDOW, "n": args.n,
            "dtype": str(model.dtype), "batched": args.batched, "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "transformers": __import__("transformers").__version__}
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / f"run_seed{args.seed}{args.tag}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"arms {arms} writes {writes} on {args.split} seed {args.seed} items {args.start}..{args.start + args.n - 1}"
          f"  config {cfg}", flush=True)
    run(model, out, args.split, args.seed, args.n, cfg, arms, writes, sanity=not args.no_sanity, start=args.start,
        batched=args.batched, **({"max_rows": args.max_rows} if args.batched else {}))


if __name__ == "__main__":
    main()
