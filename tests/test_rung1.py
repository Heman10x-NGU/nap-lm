"""Checks that experiments/rung1.py scores each arm as specified. Plain asserts:

    python tests/test_rung1.py

For a few development items, every arm is recomputed the slow, literal way: read the whole document awake from the
start, nap at the arm's window, commit, then read every later window and the question through all 28 layers from
the token ids. No shared prefix, no layer-13 shortcut. The result must equal what run_item saved, bit for bit.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

import torch  # noqa: E402

import rung1  # noqa: E402
from naplm import core  # noqa: E402
from naplm.facts import WINDOW, make_item  # noqa: E402


def literal(model, item, arm, write):
    dev = model.device
    doc = torch.tensor(item.doc, device=dev)[None]
    b = {"nap_other": item.other_window, "nap_distractor": rung1.distractor_window(item)}.get(arm, item.target_window)
    n_win = len(item.doc) // WINDOW
    cache = None
    for w in range(n_win):
        _, cache, win = core.awake(model, doc[:, w * WINDOW : (w + 1) * WINDOW], cache, read=None)
        if arm in ("nap_all", "sanity_all_write0"):      # every window: read through all 28 layers, nap, commit
            sl = slice(w * WINDOW, (w + 1) * WINDOW)
            cache = core.commit(cache, sl, core.nap(model, win, core.truncate(cache, sl.start), "damped"), write)
        elif w == b:
            sl = slice(b * WINDOW, (b + 1) * WINDOW)
            if arm != "base":
                writer = {"nap_fact_undamped": "undamped", "sanity_plain": "plain"}.get(arm, "damped")
                cand = core.nap(model, win, core.truncate(cache, sl.start), writer)
                old = core.window_entries(cache, sl)
                if arm == "random":
                    cand = core.random_edit(old, cand, rung1.item_seed(item.item_id))
                elif arm == "rescale":
                    cand = core.rescale_edit(old, cand)
                elif arm == "renorm":
                    cand = core.renorm_edit(old, cand)
                cache = core.commit(cache, sl, cand, write)
    lg, _, _ = core.awake(model, torch.tensor(item.question, device=dev)[None], cache, read="last")
    return rung1.score(lg, item)


def main():
    model, _ = core.load_model()
    writes = (0.05, 1.0)
    checked = 0
    for idx in range(3):
        item = make_item("validation", 99, idx, 8, 4, True)
        rec = rung1.run_item(model, item, writes, arms=("nap_fact", "nap_other", "random", "rescale", "renorm",
                                                        "nap_fact_undamped", "nap_distractor", "nap_all"))
        rows = {(r["arm"], r["write"]): r for r in rec["rows"]}
        assert len(rows) == len(rec["rows"]), "duplicate rows"
        print(f"item {item.item_id}: target window {item.target_window}, other window {item.other_window}, "
              f"{len(rows)} rows")
        for (arm, write), row in rows.items():
            ref = literal(model, item, arm, write)
            same = ref["logp"] == row["logp"] and ref["cand_logps"] == row["cand_logps"] and ref["acc"] == row["acc"]
            print(f"   {arm:<18} write {write:<4}  saved log p {row['logp']:+.6f}  literal {ref['logp']:+.6f}  "
                  f"identical: {same}")
            assert same
            checked += 1
        for key in (("sanity_plain", 1.0), ("sanity_write0", 0.0), ("sanity_all_write0", 0.0)):
            assert rows[key]["logp"] == rows[("base", 0.0)]["logp"], key
            assert rows[key]["cand_logps"] == rows[("base", 0.0)]["cand_logps"], key
    print(f"\n{checked} arm rows recomputed literally; all bit-identical. PASS")


if __name__ == "__main__":
    main()
