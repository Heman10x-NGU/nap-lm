"""Compare two runs of the same items row by row (e.g. float32 against float16, or batch-1 against batched).

    python experiments/compare_runs.py results/dev/arms/items_seed1.jsonl results/dev/arms/items_seed1_t4fp16.jsonl

Prints, over every (item, arm, write) row the two files share: the largest and mean absolute difference in answer
log-probability, how often the two runs pick the same word, and, for each arm, the paired change against base in
each run next to the per-item correlation of those changes. Two runs "agree" for our purposes when the arm-level
changes match and the per-item changes correlate, because every reported number is a paired difference.
"""

import json
import sys
from collections import defaultdict

import numpy as np


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["item_id"]] = {(x["arm"], x["write"]): x for x in r["rows"]}
    return out


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    ids = sorted(set(a) & set(b))
    keys = sorted({k for i in ids for k in set(a[i]) & set(b[i])})
    print(f"{len(ids)} shared items, {len(keys)} shared (arm, write) rows per item")
    d = np.array([[a[i][k]["logp"] - b[i][k]["logp"] for k in keys] for i in ids])
    same = np.mean([[a[i][k]["acc"] == b[i][k]["acc"] for k in keys] for i in ids])
    print(f"answer log p: max |diff| {np.abs(d).max():.2e}, mean |diff| {np.abs(d).mean():.2e}; "
          f"same 20-way pick on {100 * same:.2f}% of rows\n")
    by = defaultdict(list)
    print("| arm | write | change vs base, run A | run B | per-item correlation | mean |A-B| of the change |")
    print("|---|---:|---:|---:|---:|---:|")
    for k in keys:
        if k[0] == "base":
            continue
        da = np.array([a[i][k]["logp"] - a[i][("base", 0.0)]["logp"] for i in ids])
        db = np.array([b[i][k]["logp"] - b[i][("base", 0.0)]["logp"] for i in ids])
        r = np.corrcoef(da, db)[0, 1] if da.std() > 0 and db.std() > 0 else float("nan")
        by[k[0]].append(r)
        print(f"| {k[0]} | {k[1]} | {da.mean():+.4f} | {db.mean():+.4f} | {r:.4f} | {np.abs(da - db).mean():.4f} |")


if __name__ == "__main__":
    main()
