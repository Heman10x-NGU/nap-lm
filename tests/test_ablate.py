"""Check experiments/ablate.py against the saved rung-1 float32 batch-1 run (results/dev/arms/items_seed1_t4fp32_b1.jsonl).

    python tests/test_ablate.py

The default configuration must reproduce rung 1 (nap on every window, nap on the fact window) at write 1.0 and 0.25,
and every write-0 configuration must return the untouched model, to 1e-3 nats. Float32, two validation items."""
import json
import sys
import time

REPO = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/experiments")

import torch  # noqa: E402

import ablate as A  # noqa: E402
from naplm import core  # noqa: E402
from naplm.facts import make_item  # noqa: E402

model, _ = core.load_model(dtype="float32")
print("device", model.device, flush=True)
saved = [json.loads(x) for x in open(REPO + "/results/dev/arms/items_seed1_t4fp32_b1.jsonl", encoding="utf-8")]
cfg0 = json.loads(open(REPO + "/experiments/config.json", encoding="utf-8").read())


def ref(rec, arm, write):
    return next(x["logp"] for x in rec["rows"] if x["arm"] == arm and x["write"] == write)


worst = 0.0
for i in range(2):
    t0 = time.perf_counter()
    item = make_item("validation", 1, i, cfg0["n_windows"], cfg0["n_facts"], cfg0["confusable"])
    rec = saved[i]
    assert rec["item_id"] == item.item_id
    ids = torch.tensor(item.doc + item.question, device=model.device)[None]
    h, cache, hs = A.read_all(model, ids)
    base = A.score(model, h[:, -1], item)["logp"]
    cache = A.cut(cache, 0, len(item.doc))
    print(f"{item.item_id}: base {base:.6f}  saved {ref(rec, 'base', 0.0):.6f}", flush=True)
    worst = max(worst, abs(base - ref(rec, "base", 0.0)))
    checks = [("default", {}, 1.0), ("write0.25", {"write": 0.25}, 0.25), ("write0", {"write": 0.0}, 0.0)]
    for name, over, w in checks:
        cfg = {**A.D, **over}
        a = A.nap_every_window(model, item, cache, hs, cfg)["logp"]
        f = A.nap_one_window(model, item, cache, hs, cfg, item.target_window)["logp"]
        ra = ref(rec, "nap_all", w) if w else ref(rec, "base", 0.0)
        rf = ref(rec, "nap_fact", w) if w else ref(rec, "base", 0.0)
        print(f"   {name:10s} nap_all {a:.6f} (saved {ra:.6f}, diff {abs(a - ra):.1e})   "
              f"nap_fact {f:.6f} (saved {rf:.6f}, diff {abs(f - rf):.1e})", flush=True)
        worst = max(worst, abs(a - ra), abs(f - rf))
    if i == 0:
        # write 0 must give base on every code path; then one smoke run of each path at write 1
        for name, over in [("nap7-10 w0", {"lo": 7, "hi": 11, "write": 0.0}),
                           ("nap20-23 w0", {"lo": 20, "hi": 24, "write": 0.0}),
                           ("bidir indep w0", {"bidir": True, "prefix": "indep", "write": 0.0})]:
            cfg = {**A.D, **over}
            a = A.nap_every_window(model, item, cache, hs, cfg)["logp"]
            f = A.nap_one_window(model, item, cache, hs, cfg, item.target_window)["logp"]
            print(f"   {name:16s} nap_all {a:.6f}  nap_fact {f:.6f}  (base {base:.6f}; diffs {abs(a - base):.1e}, {abs(f - base):.1e})",
                  flush=True)
            worst = max(worst, abs(a - base), abs(f - base))
        # the size-only control edits, on the fact's window, must reproduce rung 1's renorm and rescale arms
        for name in ["renorm", "rescale"]:
            cfg = {**A.D, "edit": name}
            f = A.nap_one_window(model, item, cache, hs, cfg, item.target_window)["logp"]
            rf = ref(rec, name, 1.0)
            print(f"   edit {name:8s} nap_fact {f:.6f} (saved {rf:.6f}, diff {abs(f - rf):.1e})", flush=True)
            worst = max(worst, abs(f - rf))
        f = A.nap_one_window(model, item, cache, hs, {**A.D, "edit": "random"}, item.target_window)["logp"]
        print(f"   edit random   nap_fact {f - base:+.4f} (rung 1 with its own noise: {ref(rec, 'random', 1.0) - base:+.4f}; not asserted)",
              flush=True)
        for name in ["K_only", "V_only", "indep", "commit16-19", "bidir", "nap7-10"]:
            cfg = {**A.D, **A.CONFIGS[name]}
            a = A.nap_every_window(model, item, cache, hs, cfg)["logp"]
            f = A.nap_one_window(model, item, cache, hs, cfg, item.target_window)["logp"]
            print(f"   smoke {name:12s} nap_all {a - base:+.4f}  nap_fact {f - base:+.4f}", flush=True)
    print(f"   {time.perf_counter() - t0:.0f}s", flush=True)
print(f"worst |diff| on the exact checks: {worst:.2e}")
print("PASS" if worst < 1e-3 else "FAIL")
sys.exit(0 if worst < 1e-3 else 1)
