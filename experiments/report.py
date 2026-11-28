"""Tables for rung 1, from the saved per-item results only (no GPU needed).

    python experiments/report.py grid                       # difficulty grid (development items)
    python experiments/report.py arms --split validation --seed 1
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from naplm.core import paired  # noqa: E402
from naplm.facts import WORDS  # noqa: E402

RESULTS = ROOT / "results"
SPLIT_DIR = {"validation": "dev", "test": "test"}
ARMS = ["nap_fact", "nap_other", "nap_distractor", "random", "rescale", "renorm", "nap_fact_undamped", "nap_all"]


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def ci(x) -> str:
    return f"[{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"


def grid(args):
    print("| n_windows | n_facts | names | n | base acc (20-way) | 95% CI | full-vocab top-1 | mean log p | mean delay (tokens) |")
    print("|---:|---:|---|---:|---:|---|---:|---:|---:|")
    for path in sorted((RESULTS / "dev" / "grid").glob("*.jsonl")):
        recs = load(path)
        nw, nf, conf = path.stem.split("_")[:3]
        acc = np.array([r["rows"][0]["acc"] for r in recs])
        top = np.array([r["rows"][0]["top1"] for r in recs])
        lp = np.array([r["rows"][0]["logp"] for r in recs])
        b = paired(np.zeros_like(acc), acc)
        delay = np.mean([r["delay"] for r in recs])
        print(f"| {nw[2:]} | {nf[2:]} | {'confusable' if conf == 'conf' else 'distinct'} | {len(recs)} | "
              f"{100 * acc.mean():.0f}% | [{100 * b['ci95'][0]:.0f}, {100 * b['ci95'][1]:.0f}] | "
              f"{100 * top.mean():.0f}% | {lp.mean():.2f} | {delay:.0f} |")


def arms(args):
    d = RESULTS / SPLIT_DIR[args.split] / "arms"
    recs = load(d / f"items_seed{args.seed}{args.tag}.jsonl")
    n = len(recs)
    by = defaultdict(dict)    # (arm, write) -> item_id -> row
    for r in recs:
        for row in r["rows"]:
            by[(row["arm"], row["write"])][r["item_id"]] = row
    ids = [r["item_id"] for r in recs]
    if args.extra:
        # rows of a diagnostic run on the same items; its base rows must reproduce the main run's exactly
        extra = {r["item_id"]: r for r in load(d / f"items_seed{args.seed}{args.extra}.jsonl")}
        ids = [i for i in ids if i in extra]
        mism = sum(extra[i]["rows"][0]["cand_logps"] != by[("base", 0.0)][i]["cand_logps"] for i in ids)
        print(f"(merged {args.extra}: {len(ids)} items; base rows differing from the main run: {mism})\n")
        assert mism == 0
        for i in ids:
            for row in extra[i]["rows"]:
                if row["arm"] != "base":
                    by[(row["arm"], row["write"])][i] = row
        recs = [r for r in recs if r["item_id"] in extra]
        n = len(ids)
    base = by[("base", 0.0)]
    writes = sorted({w for (a, w) in by if a in ARMS})
    get = lambda key, f: np.array([by[key][i][f] for i in ids], float)  # noqa: E731
    b_lp, b_acc, b_top = get(("base", 0.0), "logp"), get(("base", 0.0), "acc"), get(("base", 0.0), "top1")
    summary = {"n": n, "split": args.split, "seed": args.seed, "arms": {}, "diffs": {}, "sanity": {}, "timing": {}}

    print(f"## {n} items ({args.split}, seed {args.seed})\n")
    print(f"base: answer log p {b_lp.mean():.3f} nats, accuracy among 20 words {100 * b_acc.mean():.1f}%, "
          f"full-vocabulary top-1 {100 * b_top.mean():.1f}%\n")
    print("Paired change against base on identical items (95% bootstrap intervals over items).\n")
    print("| arm | write | log p | Δ log p (nats) | 95% CI | sd of Δ | acc | Δ acc (pp) | 95% CI | top-1 |")
    print("|---|---:|---:|---:|---|---:|---:|---:|---|---:|")
    for arm in ARMS:
        for w in writes:
            if (arm, w) not in by:
                continue
            lp, acc, top = get((arm, w), "logp"), get((arm, w), "acc"), get((arm, w), "top1")
            p_lp, p_acc = paired(b_lp, lp), paired(b_acc, acc)
            summary["arms"][f"{arm}@{w}"] = {"logp": lp.mean(), "acc": acc.mean(), "top1": top.mean(),
                                            "d_logp": p_lp, "d_acc": p_acc}
            print(f"| {arm} | {w} | {lp.mean():.3f} | {p_lp['mean']:+.4f} | {ci(p_lp)} | {p_lp['sd']:.4f} | "
                  f"{100 * acc.mean():.1f}% | {100 * p_acc['mean']:+.1f} | "
                  f"[{100 * p_acc['ci95'][0]:+.1f}, {100 * p_acc['ci95'][1]:+.1f}] | {100 * top.mean():.1f}% |")

    print("\nPaired differences between arms (nap_fact minus control), same items.\n")
    print("| comparison | write | Δ log p (nats) | 95% CI | sd | Δ acc (pp) | 95% CI |")
    print("|---|---:|---:|---|---:|---:|---|")
    for ctrl in ("nap_other", "nap_distractor", "random", "rescale", "renorm", "nap_fact_undamped"):
        for w in writes:
            if ("nap_fact", w) not in by or (ctrl, w) not in by:
                continue
            p_lp = paired(get((ctrl, w), "logp"), get(("nap_fact", w), "logp"))
            p_acc = paired(get((ctrl, w), "acc"), get(("nap_fact", w), "acc"))
            summary["diffs"][f"nap_fact-{ctrl}@{w}"] = {"d_logp": p_lp, "d_acc": p_acc}
            print(f"| nap_fact − {ctrl} | {w} | {p_lp['mean']:+.4f} | {ci(p_lp)} | {p_lp['sd']:.4f} | "
                  f"{100 * p_acc['mean']:+.1f} | [{100 * p_acc['ci95'][0]:+.1f}, {100 * p_acc['ci95'][1]:+.1f}] |")

    # Specificity, from the 20 saved candidate log-probs: which words does an edit move? The target's word, the
    # words of the OTHER planted facts in the same document, or the candidate words that appear nowhere in it.
    print("\nWhich candidate words move (mean change in log p against base, nats; 95% CI over items).\n")
    print("| arm | write | target word | other planted words | absent words | target − best other planted |")
    print("|---|---:|---:|---:|---:|---:|")
    recmap = {r["item_id"]: r for r in recs}

    def groups(i, row):
        lp = np.array(row["cand_logps"])
        r = recmap[i]
        tgt = r["answer_index"]
        planted = [WORDS.index(w) for w in r["words"] if WORDS.index(w) != tgt]
        absent = [k for k in range(len(WORDS)) if k != tgt and k not in planted]
        return lp[tgt], lp[planted].mean(), lp[absent].mean(), lp[tgt] - lp[planted].max()

    g0 = np.array([groups(i, base[i]) for i in ids])
    for arm in ARMS:
        for w in writes:
            if (arm, w) not in by:
                continue
            g = np.array([groups(i, by[(arm, w)][i]) for i in ids])
            cells = [paired(g0[:, k], g[:, k]) for k in range(4)]
            summary.setdefault("specificity", {})[f"{arm}@{w}"] = cells
            print(f"| {arm} | {w} | " + " | ".join(f"{c['mean']:+.4f} {ci(c)}" for c in cells) + " |")

    print("\nSanity arms (must equal base):\n")
    for key in (("sanity_plain", 1.0), ("sanity_write0", 0.0), ("sanity_all_write0", 0.0)):
        if key not in by:
            continue
        dl = np.abs(get(key, "logp") - b_lp)
        dc = max(np.abs(np.array(by[key][i]["cand_logps"]) - np.array(base[i]["cand_logps"])).max() for i in ids)
        exact = int(sum(by[key][i]["logp"] == base[i]["logp"] and by[key][i]["cand_logps"] == base[i]["cand_logps"]
                        for i in ids))
        summary["sanity"][key[0]] = {"max_abs_dlogp": float(dl.max()), "max_abs_dcand": float(dc), "exact": exact}
        print(f"- {key[0]} (write {key[1]}): max |Δ log p| = {dl.max():.3e}, max |Δ| over the 20 candidate "
              f"log-probs = {dc:.3e}, items bit-identical to base: {exact}/{n}")

    print("\nTiming (seconds per item):\n")
    t_base = np.mean([by[("base", 0.0)][i]["seconds"] for i in ids])
    naps = defaultdict(list)
    for r in recs:
        for k, v in r["nap_seconds"].items():
            naps[k.split("@")[0]].append(v)
    print(f"- base pass (whole document + question): {t_base:.2f}")
    for k, v in naps.items():
        print(f"- building the {k} candidate (nap, or control from the nap): {np.mean(v):.3f}")
    per_arm = {}
    for arm in ARMS + ["sanity_plain", "sanity_write0", "sanity_all_write0"]:
        rows = [sum(by[(arm, w)][i]["seconds"] for w in set(writes) | {0.0, 1.0} if (arm, w) in by) for i in ids]
        if any(rows):
            per_arm[arm] = float(np.mean(rows))
    for arm, s in per_arm.items():
        print(f"- {arm}: reading the rest of the document after the edit, all its write values: {s:.2f}")
    total = np.mean([r["total_seconds"] for r in recs])
    print(f"- everything for one item (all arms, writes and sanity arms): {total:.2f}  "
          f"-> 1,000 items: {1000 * total / 3600:.1f} h")
    summary["timing"] = {"base": float(t_base), "naps": {k: float(np.mean(v)) for k, v in naps.items()},
                         "per_arm_suffix": per_arm, "total_per_item": float(total)}
    (d / f"summary_seed{args.seed}{args.tag}.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # the Windows console default (cp1252) has no Greek letters
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["grid", "arms"])
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--extra", default="", help="tag of a diagnostic run on the same items to merge")
    ap.add_argument("--tag", default="", help="tag of the run to report (e.g. _t4fp16)")
    args = ap.parse_args()
    grid(args) if args.mode == "grid" else arms(args)


if __name__ == "__main__":
    main()
