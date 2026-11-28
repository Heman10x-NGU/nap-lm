"""Memory and speed of the rung-2 training forward on one GPU, float32. Run from /content/nap-lm."""
import sys
import time

sys.path.insert(0, "/content/nap-lm")
sys.path.insert(0, "/content/nap-lm/experiments")
import torch

from naplm import core, data
from naplm import gates as G
from naplm.facts import WINDOW


def sync():
    torch.cuda.synchronize()


model, _ = core.load_model()
print("weights GiB", torch.cuda.memory_allocated() / 2**30, flush=True)
docs = data.dev_prose_docs(8)
scale = G.calibrate_scale(model, [docs[5]], 8)
for n in (8, 4):
    for kind in ("nap", "control"):
        gates = G.make_gates(kind, scale).to(model.device)
        times = []
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for k in range(4):
            ids = torch.as_tensor(docs[k][: n * WINDOW], dtype=torch.long, device=model.device)[None]
            sync()
            t0 = time.perf_counter()
            base = G.base_pass(model, ids)
            sync()
            t1 = time.perf_counter()
            out = G.stream(model, base, gates)
            sync()
            t2 = time.perf_counter()
            out["loss"].backward()
            sync()
            t3 = time.perf_counter()
            times.append((t1 - t0, t2 - t1, t3 - t2, t3 - t0))
            del out, base
        print(f"train N={n} {kind:<7}: peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; per doc "
              f"(base, stream fwd, backward, total) s: " + "  ".join(f"({a:.2f},{b:.2f},{c:.2f},{d:.2f})" for a, b, c, d in times),
              flush=True)
# evaluation cost per document (no grad), N=8
with torch.no_grad():
    ids = torch.as_tensor(docs[0], dtype=torch.long, device=model.device)[None]
    for _ in range(2):
        sync(); t0 = time.perf_counter()
        base = G.base_pass(model, ids); sync(); t1 = time.perf_counter()
        G.stream(model, base, G.make_gates("nap", scale).to(model.device)); sync(); t2 = time.perf_counter()
        G.stream(model, base, G.make_gates("control", scale).to(model.device)); sync(); t3 = time.perf_counter()
    print(f"eval N=8: base pass {t1 - t0:.2f}s, nap stream {t2 - t1:.2f}s, control stream {t3 - t2:.2f}s", flush=True)
print("dev prose docs at N=8:", len(docs), " at N=4:", len(data.dev_prose_docs(4)))
