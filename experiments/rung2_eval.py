"""Rung 2 evaluation, paired on identical documents and items, float32 (DESIGN.md, "Rung 2").

    # prose: mean loss over windows 1..N-1
    python experiments/rung2_eval.py prose --split dev --n-windows 8 --nap NAP/gates.pt --control CONTROL/gates.pt
    # recall: planted-fact items (validation split, seed 1, the 200 items of rung 1)
    python experiments/rung2_eval.py recall --split dev --seed 1 --n 200 --nap NAP/gates.pt --control CONTROL/gates.pt
    # tables from the saved rows (no GPU)
    python experiments/rung2_eval.py report --split dev
    # training curves (no GPU)
    python experiments/rung2_eval.py curve --log results/rung2/train/nap_s0/log.json

Arms (every one read from the same base pass of the same document):
  base             gates bypassed: the untouched model
  nap_gates        trained NapGates, napping on every window
  control_gates    trained RescaleGates, no nap
  nap_all@W        untrained napping on every window at write W (constant gates; reference). Prose: 0.05, 0.25, 1.0;
                   recall: 0.25, 1.0. nap_all@W on recall reproduces rung1.nap_all (tests/test_gates.py, test b).

--split dev      prose: WikiText-103 validation; recall: planted-fact items from the validation split
--split heldout  prose: the reserved last 2.5M tokens of WikiText-103 train; recall: planted-fact items from the
                 test split. Same code. Not run during development.

Rows go to results/<dev|heldout>/rung2/{prose,recall}<tag>.jsonl, one JSON line per document or item, with every
arm's numbers, so each table can be recomputed without a GPU; a rerun skips documents and items already there.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from naplm import core, data  # noqa: E402
from naplm import gates as G  # noqa: E402
from naplm.core import WRITE_LO  # noqa: E402

RESULTS = ROOT / "results"
SPLIT_DIR = {"dev": "dev", "heldout": "heldout"}
FACT_SPLIT = {"dev": "validation", "heldout": "test"}
PROSE_ARMS = ("base", "nap_gates", "control_gates", "nap_all@0.05", "nap_all@0.25", "nap_all@1.0")
RECALL_ARMS = ("base", "nap_gates", "control_gates", "nap_all@0.25", "nap_all@1.0")


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def arm_gates(arm, trained, device):
    if arm == "base":
        return None
    if arm.startswith("nap_all@"):
        return G.constant_nap_gates(torch.ones(G.SHAPE), float(arm.split("@")[1])).to(device)
    return trained[arm]


def done_keys(path: Path, key: str) -> set:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)[key] for line in f if line.strip()}


def load_trained(args, arms, device):
    trained = {}
    for arm, path in (("nap_gates", args.nap), ("control_gates", args.control)):
        if arm in arms:
            if path is None:
                raise SystemExit(f"arm {arm} needs its checkpoint")
            trained[arm] = G.load_gates(path, device)
            want = "nap" if arm == "nap_gates" else "control"
            assert trained[arm].kind == want, f"{path} holds {trained[arm].kind} gates, not {want}"
    return trained


@torch.no_grad()
def prose(model, args, arms, trained, out):
    docs = data.dev_prose_docs(args.n_windows) if args.split == "dev" else data.heldout_prose_docs(args.n_windows)
    docs = docs[args.start : args.start + args.n] if args.n else docs[args.start :]
    have = done_keys(out, "doc")
    t_all = time.perf_counter()
    for j, doc in enumerate(docs):
        k = args.start + j
        if k in have:
            continue
        t = time.perf_counter()
        ids = torch.as_tensor(doc, dtype=torch.long, device=model.device)[None]
        base = G.base_pass(model, ids)
        rec = {"doc": k, "n_windows": args.n_windows, "count": base["count"][1:], "arms": {}, "gate_mean": {}}
        for arm in arms:
            if arm == "base":
                nll = base["nll"][1:]
            else:
                ks = {} if arm in trained else None
                o = G.stream(model, base, arm_gates(arm, trained, model.device), keep_stats=ks)
                nll = [x.item() for x in o["nll"][1:]]
                if ks is not None:
                    rec["gate_mean"][arm] = G.keep_means(ks)
            rec["arms"][arm] = {"loss": sum(nll) / sum(rec["count"]), "nll": nll}
        _sync()
        rec["seconds"] = time.perf_counter() - t
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if (j + 1) % 10 == 0 or j == len(docs) - 1:
            print(f"  prose doc {j + 1}/{len(docs)}  {rec['seconds']:.1f} s/doc  "
                  f"(elapsed {time.perf_counter() - t_all:.0f}s)", flush=True)


@torch.no_grad()
def recall(model, args, arms, trained, out):
    import rung1
    from naplm.facts import make_item

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    have = done_keys(out, "item_id")
    t_all = time.perf_counter()
    for i in range(args.start, args.start + args.n):
        item = make_item(FACT_SPLIT[args.split], args.seed, i, cfg["n_windows"], cfg["n_facts"], cfg["confusable"])
        if item.item_id in have:
            continue
        t = time.perf_counter()
        dev = model.device
        base = G.base_pass(model, torch.tensor(item.doc, device=dev)[None],
                           tail=torch.tensor(item.question, device=dev)[None], loss=False)
        rows = []
        for arm in arms:
            if arm == "base":
                lg = base["tail_logits"]
            else:
                lg = G.stream(model, base, arm_gates(arm, trained, dev), tail=True, loss_from=base["n_windows"])[
                    "tail_logits"]
            rows.append({"arm": arm, **rung1.score(lg, item)})
        _sync()
        rec = {**item.meta(), "rows": rows, "seconds": time.perf_counter() - t}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if (i - args.start + 1) % 10 == 0 or i == args.start + args.n - 1:
            print(f"  recall item {i + 1}/{args.start + args.n}  {rec['seconds']:.1f} s/item  "
                  f"(elapsed {time.perf_counter() - t_all:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- report (no GPU)

def _load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _fmt(p, scale=1.0, digits=4):
    return (f"{p['mean'] * scale:+.{digits}f} [{p['ci95'][0] * scale:+.{digits}f}, {p['ci95'][1] * scale:+.{digits}f}]")


def _merge(rows, split_dir: Path, mode: str, merge):
    """Add the non-base arms of other runs on the same documents/items (files <mode><tag>.jsonl) to `rows`, renamed
    <arm><tag>. Their base arm must equal this run's exactly, document by document (or item by item)."""
    key = "doc" if mode == "prose" else "item_id"
    extra = []
    for t in merge or ():
        other = {r[key]: r for r in _load(split_dir / f"{mode}{t}.jsonl")}
        for r in rows:
            o = other[r[key]]
            if mode == "prose":
                assert o["arms"]["base"] == r["arms"]["base"], f"base differs for document {r[key]} in {t}"
                for a, v in o["arms"].items():
                    if a != "base":
                        r["arms"][a + t] = v
                        if a in o.get("gate_mean", {}):
                            r["gate_mean"][a + t] = o["gate_mean"][a]
            else:
                ob = {x["arm"]: x for x in o["rows"]}
                rb = {x["arm"]: x for x in r["rows"]}
                assert ob["base"] == rb["base"], f"base differs for item {r[key]} in {t}"
                r["rows"] += [{**x, "arm": x["arm"] + t} for x in o["rows"] if x["arm"] != "base"]
        names = (o["arms"] if mode == "prose" else {x["arm"]: 1 for x in o["rows"]})
        extra += [a + t for a in names if a != "base"]
    return extra


def report(split_dir: Path, tag: str, merge=None) -> dict:
    summary = {}
    pp = split_dir / f"prose{tag}.jsonl"
    if pp.exists():
        rows = _load(pp)
        arms = [a for a in PROSE_ARMS if a in rows[0]["arms"]] + _merge(rows, split_dir, "prose", merge)
        loss = {a: np.array([r["arms"][a]["loss"] for r in rows]) for a in arms}
        s = {"n_docs": len(rows), "loss": {a: float(loss[a].mean()) for a in arms}, "gain_vs_base": {}}
        print(f"\nprose ({pp.name}): {len(rows)} documents of {rows[0]['n_windows']} windows; loss over windows 1..N-1."
              f" Gain = base loss - arm loss (positive = better), nats/token, 95% paired bootstrap over documents.")
        print("| arm | mean loss | gain vs base |\n|---|---:|---:|")
        for a in arms:
            if a != "base":   # paired(before, after) = mean(after - before): gain = base - arm
                s["gain_vs_base"][a] = core.paired(loss[a], loss["base"])
            print(f"| {a} | {loss[a].mean():.5f} | {'' if a == 'base' else _fmt(s['gain_vs_base'][a], digits=5)} |")
        s["nap_minus_control_gain"] = {}
        for c in [a for a in arms if a.startswith("control_gates")] if "nap_gates" in arms else []:
            s["nap_minus_control_gain"][c] = core.paired(loss["nap_gates"], loss[c])
            print(f"| nap_gates vs {c} ({c} loss - nap loss) | | "
                  f"{_fmt(s['nap_minus_control_gain'][c], digits=5)} |")
        s["sd_per_doc_vs_base"] = {a: v["sd"] for a, v in s["gain_vs_base"].items()}
        for a in arms:
            if a in rows[0]["gate_mean"]:
                gm = {kv: np.mean([r["gate_mean"][a][kv] for r in rows], axis=0) for kv in "KV"}
                s[f"gate_mean_{a}"] = {kv: [float(x) for x in gm[kv]] for kv in "KV"}
                what = "mean keep (1 = old entry kept, 0 = candidate written)" if a.startswith("nap_gates") else \
                    "mean factor 2*sigmoid(.) (1 = unchanged)"
                print(f"\n{a}: {what}, per layer, over all entries of all windows of the {len(rows)} documents")
                print("| layer | K | V |\n|---:|---:|---:|")
                for j in range(len(gm["K"])):
                    print(f"| {WRITE_LO + j} | {gm['K'][j]:.4f} | {gm['V'][j]:.4f} |")
        summary["prose"] = s
    rp = split_dir / f"recall{tag}.jsonl"
    if rp.exists():
        rows = _load(rp)
        extra = _merge(rows, split_dir, "recall", merge)
        by = [{x["arm"]: x for x in r["rows"]} for r in rows]
        arms = [a for a in RECALL_ARMS if a in by[0]] + extra
        lp = {a: np.array([b[a]["logp"] for b in by]) for a in arms}
        ac = {a: np.array([b[a]["acc"] for b in by]) for a in arms}
        s = {"n_items": len(rows), "logp": {a: float(lp[a].mean()) for a in arms},
             "acc": {a: float(ac[a].mean()) for a in arms}, "vs_base": {}, "vs_control": {}}
        print(f"\nrecall ({rp.name}): {len(rows)} items. Change = arm - base (positive = better), 95% paired "
              f"bootstrap over items; accuracy among the 20 words, in points.")
        print("| arm | answer log p | accuracy | change in log p vs base | change in accuracy vs base |\n"
              "|---|---:|---:|---:|---:|")
        for a in arms:
            if a != "base":
                s["vs_base"][a] = {"logp": core.paired(lp["base"], lp[a]), "acc": core.paired(ac["base"], ac[a])}
            v = s["vs_base"].get(a)
            print(f"| {a} | {lp[a].mean():.4f} | {100 * ac[a].mean():.1f}% | "
                  f"{'' if v is None else _fmt(v['logp'])} | {'' if v is None else _fmt(v['acc'], 100, 1)} |")
        for c in [a for a in arms if a.startswith("control_gates")]:
            for a in arms:
                if a != "base" and not a.startswith("control_gates"):
                    s["vs_control"][f"{a} vs {c}"] = v = {"logp": core.paired(lp[c], lp[a]),
                                                          "acc": core.paired(ac[c], ac[a])}
                    print(f"| {a} vs {c} | | | {_fmt(v['logp'])} | {_fmt(v['acc'], 100, 1)} |")
        summary["recall"] = s
    name = f"summary{tag}{''.join(merge or ())}.json"
    (split_dir / name).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def curve(log_path: Path, parts: int = 10):
    """Training loss minus base loss on the same documents, averaged over consecutive tenths of training."""
    log = json.loads(Path(log_path).read_text(encoding="utf-8"))
    d = np.array([x["loss"] - x["base_loss"] for x in log])
    g = np.array([x["gate_mean"] for x in log])
    print(f"\n{log_path}: {len(log)} documents. Training loss - base loss on the same tokens (nats/token), mean over "
          f"each tenth of training, with the mean gate value at the end of that tenth")
    print("| documents | loss - base | standard error | gate mean |\n|---|---:|---:|---:|")
    for chunk, gc in zip(np.array_split(d, parts), np.array_split(g, parts)):
        print(f"| {len(chunk)} | {chunk.mean():+.5f} | {chunk.std(ddof=1) / np.sqrt(len(chunk)):.5f} | {gc[-1]:.4f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prose", "recall", "report", "curve"])
    ap.add_argument("--log", type=Path, nargs="*", help="curve: training log.json files")
    ap.add_argument("--split", default="dev", choices=["dev", "heldout"])
    ap.add_argument("--nap", type=Path, help="trained NapGates checkpoint (gates.pt)")
    ap.add_argument("--control", type=Path, help="trained RescaleGates checkpoint (gates.pt)")
    ap.add_argument("--arms", default="all", help="comma list, or 'all'")
    ap.add_argument("--n-windows", type=int, default=8, help="prose document length in windows")
    ap.add_argument("--n", type=int, default=0, help="documents (prose; 0 = all) or items (recall)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1, help="planted-fact item seed (recall)")
    ap.add_argument("--config", type=Path, default=ROOT / "experiments" / "config.json",
                    help="planted-fact layout (n_windows, n_facts, confusable)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--merge", nargs="*", help="report: tags of other runs on the same documents/items whose "
                    "non-base arms are added as <arm><tag> (their base must match exactly)")
    args = ap.parse_args()

    if args.mode == "curve":
        for p in args.log:
            curve(p)
        return
    split_dir = RESULTS / SPLIT_DIR[args.split] / "rung2"
    split_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "report":
        report(split_dir, args.tag, args.merge)
        return
    all_arms = PROSE_ARMS if args.mode == "prose" else RECALL_ARMS
    arms = all_arms if args.arms == "all" else tuple(a for a in args.arms.split(",") if a)
    assert set(arms) <= set(all_arms) and arms[0] == "base", arms
    if args.mode == "recall" and args.n <= 0:
        raise SystemExit("recall needs --n")
    model, _ = core.load_model()
    if model.dtype != torch.float32:
        raise SystemExit("rung-2 evaluations are reported in float32")
    trained = load_trained(args, arms, model.device)
    out = split_dir / f"{args.mode}{args.tag}.jsonl"
    meta = {"mode": args.mode, "split": args.split, "arms": arms, "args": {k: str(v) for k, v in vars(args).items()},
            "checkpoints": {a: str(p) for a, p in (("nap_gates", args.nap), ("control_gates", args.control)) if p},
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "transformers": __import__("transformers").__version__}
    (split_dir / f"run_{args.mode}{args.tag}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{args.mode} on {args.split}: arms {arms} -> {out}", flush=True)
    (prose if args.mode == "prose" else recall)(model, args, arms, trained, out)
    report(split_dir, args.tag)


if __name__ == "__main__":
    main()
