"""Rung 2: train the gates (DESIGN.md, "Rung 2"). Backbone frozen; Adam on the 92,160 gate parameters only.

    python experiments/rung2_train.py --arm nap --seed 0 --lr 3e-2 --tokens 1000000 --n-windows 8 --accum 4 \
        --out results/rung2/train/nap_s0

    --arm nap       NapGates: every window is napped and committed through the gates (naplm/gates.py)
    --arm control   RescaleGates: every window's own entries rescaled through the gates; no nap

One document per forward (batch 1); each optimiser step averages the gradient of --accum documents. Training
documents are WikiText-103 `train` cut into n_windows*256 tokens, visited in an order seeded by --seed only, never
reaching the reserved held-out tail (naplm/data.py). The --tokens budget counts document tokens.

Writes to --out:
  gates.pt      the trained gates, with their fixed per-dimension scale
  log.json      one record per document: loss with the gates, the base model's loss on the same tokens, mean gate value
  config.json   arguments, source hash, git state, versions, GPU, measured speed and memory
  state.pt      resumable state (gates, optimiser, log), rewritten every --save-every steps; a rerun with the same
                --out continues from it
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# Deterministic kernels, so the same seed gives the same training run. Without them the attention backward
# accumulates in a varying order and gradients differ by about 1e-7 from run to run (measured on a T4; costs ~13%).
# The cuBLAS setting must be in place before CUDA starts, hence at import.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from naplm import core, data  # noqa: E402
from naplm import gates as G  # noqa: E402


def deterministic():
    torch.use_deterministic_algorithms(True)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def source_state() -> dict:
    """sha256 over the project's source files (path and bytes), plus git state when a repository is present."""
    h = hashlib.sha256()
    for p in sorted(list(ROOT.glob("naplm/*.py")) + list(ROOT.glob("experiments/*.py")) + list(ROOT.glob("tests/*.py"))):
        h.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    out = {"source_sha256": h.hexdigest()}
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True,  # noqa: E731
                                        check=True).stdout.strip()
        out["git_head"] = git("rev-parse", "HEAD")
        out["git_dirty"] = git("status", "--porcelain").splitlines()
    except Exception as e:  # no git, or not a repository
        out["git"] = f"unavailable: {type(e).__name__}"
    return out


def environment(model) -> dict:
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
            "dtype": str(model.dtype), "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "model": core.MODEL, "revision": core.MODEL_REVISION}


def doc_loss(model, gates, doc, keep_stats=None):
    """(loss with the gates, a tensor carrying gradient if grad mode is on; base loss on the same tokens, a float)."""
    ids = torch.as_tensor(doc, dtype=torch.long, device=model.device)[None]
    base = G.base_pass(model, ids)
    out = G.stream(model, base, gates, keep_stats=keep_stats)
    return out["loss"], G.base_loss(base)


def train(model, gates, opt, n_windows: int, seed: int, n_docs: int, accum: int, log: list, on_step=None):
    """Train from document len(log) to n_docs (a multiple of accum). Appends one record per document to `log`;
    calls on_step(step) after every optimiser step."""
    order = data.train_order(n_windows, seed)
    assert n_docs % accum == 0 and len(log) % accum == 0
    opt.zero_grad(set_to_none=True)
    for j in range(len(log), n_docs):
        k = int(order[j])
        t = time.perf_counter()
        ks = {}
        loss, bl = doc_loss(model, gates, data.train_doc(n_windows, k), keep_stats=ks)
        (loss / accum).backward()
        _sync()
        keep = sum(float(v[0]) for v in ks.values()) / sum(v[1] for v in ks.values())
        log.append({"doc": j, "train_doc": k, "loss": loss.item(), "base_loss": bl, "gate_mean": keep,
                    "seconds": time.perf_counter() - t})
        if (j + 1) % accum == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)
            if on_step is not None:
                on_step((j + 1) // accum)
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["nap", "control"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--tokens", type=int, required=True, help="document tokens to train on")
    ap.add_argument("--n-windows", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4, help="documents per optimiser step")
    ap.add_argument("--save-every", type=int, default=10, help="optimiser steps between resumable states")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    deterministic()
    args.out.mkdir(parents=True, exist_ok=True)
    model, _ = core.load_model()
    if model.dtype != torch.float32:
        raise SystemExit("training runs in float32")
    L = data.doc_len(args.n_windows)
    n_docs = args.tokens // L // args.accum * args.accum
    cut = data.train_cut()

    state_path = args.out / "state.pt"
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        if st["args"] != {k: str(v) for k, v in vars(args).items() if k != "save_every"}:
            raise SystemExit(f"{state_path} was written with different arguments: {st['args']}")
        gates = G.make_gates(args.arm, st["gates"]["scale"]).to(model.device)
        gates.load_state_dict(st["gates"])
        log, cfg = st["log"], st["config"]
        print(f"resuming at document {len(log)} of {n_docs}", flush=True)
    else:
        t = time.perf_counter()
        scale = G.calibrate_scale(model, data.calibration_docs(args.n_windows), args.n_windows)
        gates = G.make_gates(args.arm, scale).to(model.device)
        log = []
        cfg = {"args": {k: str(v) for k, v in vars(args).items()}, **source_state(), **environment(model),
               "n_docs": n_docs, "doc_tokens": L, "gate_params": G.n_params(gates),
               "calibration_docs": f"training documents 0..{data.CALIBRATION_DOCS - 1} in stream order",
               "calibration_seconds": time.perf_counter() - t,
               "train_stream_tokens": int(len(data.stream_ids("train"))), "heldout_tail_starts_at": int(cut),
               "approximation": "no gradient through the nap candidate (computed under no_grad from the detached "
                                "history); see naplm/gates.py"}
    opt = torch.optim.Adam(gates.parameters(), lr=args.lr)
    if state_path.exists():
        opt.load_state_dict(st["opt"])
    order = data.train_order(args.n_windows, args.seed)[:n_docs]
    cfg["last_token_index_trained"] = int((int(order.max()) + 1) * L - 1)
    assert cfg["last_token_index_trained"] < cut, "training would reach the held-out tail"
    print(f"arm {args.arm}  lr {args.lr}  {n_docs} documents of {L} tokens  accum {args.accum}  "
          f"{G.n_params(gates)} gate parameters  last token used {cfg['last_token_index_trained']} < tail {cut}",
          flush=True)

    def save_state(step):
        if step % args.save_every and len(log) != n_docs:
            return
        st = {"args": {k: str(v) for k, v in vars(args).items() if k != "save_every"}, "config": cfg,
              "gates": {k: v.detach().cpu() for k, v in gates.state_dict().items()}, "opt": opt.state_dict(),
              "log": log}
        torch.save(st, args.out / "state.tmp")
        os.replace(args.out / "state.tmp", state_path)
        r = log[-args.accum * args.save_every :]
        print(f"  step {step}  docs {len(log)}/{n_docs}  loss-base (last {len(r)} docs) "
              f"{np.mean([x['loss'] - x['base_loss'] for x in r]):+.5f}  gate mean {r[-1]['gate_mean']:.4f}  "
              f"{np.mean([x['seconds'] for x in r]):.2f} s/doc  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB",
              flush=True)

    torch.cuda.reset_peak_memory_stats()
    train(model, gates, opt, args.n_windows, args.seed, n_docs, args.accum, log, on_step=save_state)
    cfg["peak_memory_GiB"] = torch.cuda.max_memory_allocated() / 2**30
    cfg["seconds_per_doc_median"] = float(np.median([x["seconds"] for x in log]))
    G.save_gates(gates, args.out / "gates.pt", config=json.dumps(cfg))
    (args.out / "log.json").write_text(json.dumps(log), encoding="utf-8")
    (args.out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(f"done: {args.out / 'gates.pt'}", flush=True)


if __name__ == "__main__":
    main()
