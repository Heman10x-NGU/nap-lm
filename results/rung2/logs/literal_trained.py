"""Bug check for a positive result: recompute the saved development prose rows of the TRAINED gates the literal way
(tests/test_gates.py: literal) on the first 3 documents and compare per-window losses. Run from /content/nap-lm:
    python /content/literal_trained.py results/dev/rung2/prose.jsonl nap_gates results/rung2/train/nap_s0/gates.pt ...
"""
import json
import sys

sys.path.insert(0, "/content/nap-lm")
sys.path.insert(0, "/content/nap-lm/tests")
import torch

import test_gates as T
from naplm import core, data
from naplm import gates as G

model, _ = core.load_model()
docs = data.dev_prose_docs(8)
args = sys.argv[1:]
for k in range(0, len(args), 3):
    rows_path, arm, ckpt = args[k : k + 3]
    rows = [json.loads(l) for l in open(rows_path, encoding="utf-8")]
    gates = G.load_gates(ckpt, model.device)
    for r in rows[:3]:
        ids = torch.as_tensor(docs[r["doc"]], dtype=torch.long, device=model.device)[None]
        ref = T.literal(model, ids, gates)[1:]
        saved = r["arms"][arm]["nll"]
        d = max(abs(a - b) / c for a, b, c in zip(saved, ref, r["count"]))
        lit = sum(ref) / sum(r["count"])
        print(f"{rows_path} {arm} doc {r['doc']}: saved loss {r['arms'][arm]['loss']:.6f}  literal {lit:.6f}  "
              f"base {r['arms']['base']['loss']:.6f}  max per-window |diff| {d:.2e}", flush=True)
