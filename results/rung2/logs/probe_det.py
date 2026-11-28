"""Does deterministic mode make the gate gradient reproducible, and what does it cost? N=8, one document."""
import os
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, "/content/nap-lm")
import torch

DET = sys.argv[1] == "det"
if DET:
    torch.use_deterministic_algorithms(True)
from naplm import core, data
from naplm import gates as G
from naplm.facts import WINDOW

model, _ = core.load_model()
docs = data.dev_prose_docs(8)
scale = G.calibrate_scale(model, [docs[5]], 8)
for kind in ("control", "nap"):
    grads, times = [], []
    for rep in range(3):
        gates = G.make_gates(kind, scale).to(model.device)
        ids = torch.as_tensor(docs[1], dtype=torch.long, device=model.device)[None]
        torch.cuda.synchronize(); t = time.perf_counter()
        base = G.base_pass(model, ids)
        G.stream(model, base, gates)["loss"].backward()
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
        grads.append(torch.cat([p.grad.flatten() for p in gates.parameters()]))
    same = all(torch.equal(grads[0], g) for g in grads[1:])
    print(f"det={DET} {kind}: gradients identical over 3 runs: {same}; max |diff| "
          f"{max((grads[0] - g).abs().max().item() for g in grads[1:]):.3e}; seconds {[round(x, 2) for x in times]}; "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
