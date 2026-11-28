# Design v2: can a frozen language model improve its own notes?

Status: **rung 0 passes; rung 1 has its held-out result; rung 2 as designed did not pass on development data; a no-training variant found afterwards has a frozen held-out plan ('Rung 1b', below). Results are logged in FINDINGS.md.** Version 1 was reviewed adversarially by a second model (GPT-6.2 Astra) and against the neuroscience literature; the changes are listed at the end.

## The question

When a transformer reads a token, each layer stores a key and a value for it. Later tokens read the past only through these stored entries (the KV cache). The entries are written once, in a single pass, and never revised.

**If a frozen model re-reads a passage it has just finished and rewrites its stored entries for that passage, can it use that passage better later?**

"Use better" is defined narrowly on purpose: answer a question about a specific fact in the rewritten passage, after a delay, more often than without the rewrite, and more often than after rewriting an unrelated passage with the same compute.

## What exists already

| Work | Refiner | Backbone | Trained on | Measured |
|---|---|---|---|---|
| Lee et al., *Sample-Efficient In-Context Adaptation via Sleep* ([2611.32802](https://arxiv.org/abs/2611.32802)) | the model's own full stack, N−1 extra passes per 256-token window, learned gates on K/V | trained from scratch, 107M–1.2B | 2B–98B tokens of web text | long-context loss, few-shot tasks |
| Lee et al., *Language Models Need Sleep* ([2605.26099](https://arxiv.org/abs/2605.26099)) | extra passes that write into state-space "fast weights", then the cache is evicted | from scratch, or pretrained Ouro / Jet-Nemotron with the full model fine-tuned | task data | multi-hop retrieval, arithmetic after eviction |
| Oomerjee et al., *Bottlenecked Transformers* (ICLR 2026) | a separate small adapter network that rewrites the cache per chunk | **frozen** | supervised reasoning traces | downstream reasoning |

What none of them report: a frozen model rewriting its cache **with its own layers**, with no training at all or with only a few thousand gate parameters, tested for whether the rewritten passage specifically is recalled better.

This is a narrow gap, not an empty field.

## Evidence this design starts from

From [loop-lab](https://github.com/Heman10x-NGU/loop-lab), same model:

| Measured | Bearing on this design |
|---|---|
| Re-running layers 12–15 with two half-steps changes each layer's update by about 16%, in a specific direction: the opposite change hurts, random changes of the same size do nothing | The second look carries information. Whether that information is useful *as memory* is untested. |
| The same loop used for prediction gives no gain on single-token answers and slightly worse perplexity | Motivates trying the extra passes on memory. It is not evidence that memory will benefit. |
| A naive second pass costs 0.155 nats/token on prose; two half-steps cost 0.005 | Damped steps keep states close to what later layers expect when *predicting*. Whether the same holds when *writing* must be tested against undamped and step-scaled writers. |
| A step-size change with no extra passes moved one benchmark as much as the loop | Every result needs a control that edits the cache with zero extra passes. |

## Mechanism, stated exactly

Notation: window `[s..e]` is the 256 tokens just finished. `P` is the cache for positions before `s`. Layers are 0–27.

```
awake(window, P):                       # the unmodified model
    logits, old[0..27], h12 = plain forward of the window, reading P
    return logits, old, h12             # old[l] = K/V of the window at layer l

nap(h12, P):                            # one extra pass over the finished window
    h = h12                             # state entering layer 12, saved from the awake pass
    for l in 12..15:
        y, written = block_l(h, cache=P[l])        # FIRST call: runs on the state entering layer l
        if l > 12: cand[l] = written               #   -> these are layer l's candidate K/V
        m = h + 0.5 * (y - h)
        y2, _ = block_l(m, cache=P[l])             # second call writes nothing
        h = m + 0.5 * (y2 - m)
    for l in 16..27:
        h, cand[l] = block_l(h, cache=P[l])        # one ordinary pass carries the refinement upward
    return cand                                    # candidates exist for layers 13..27 only

commit(P, old, cand, gate):
    for l in 0..12:  new[l] = old[l]                                   # untouched, by construction
    for l in 13..27: new[l] = gate_l * old[l] + (1 - gate_l) * cand[l]
    return concat(P, new)               # built out of place; P itself is never mutated
```

Rules that make it correct:

1. **A layer's entry is rebuilt from the refined state that enters that layer.** Layer 12's entering state is unchanged, so its entry is unchanged. Entries change at layers 13–27 and nowhere else. This is a test: any difference below layer 13 is a bug.
2. **The prefix cache is read-only during a nap.** The standard cache appends on every call, which would show the window to the model twice. Every call gets the same immutable prefix, the same absolute positions and the same causal mask. Candidates are captured into a scratch cache.
3. **Keys are captured, not recomputed by hand.** Qwen normalises keys per head and applies rotary positions before caching. Running the block and reading what it writes is the only way to get the same thing the awake pass would store.
4. **The awake path has an explicit bypass.** With naps off, output is bit-identical to the base model. A saturated sigmoid cannot guarantee that; a bypass can.
5. **The last awake prediction of a window is made before its nap.** The first token of the next window is the first one that can see rewritten memory.

Gate for rung 2: per dimension, `gate = sigmoid(w1*cand + w2*old + c)`, separate for K and V. 3 × 1,024 × 2 × 15 layers = **92,160 parameters**. Initialised so 5% of the candidate is written, because a gate initialised to "keep everything" has no gradient.

## The experiments

### Rung 0. Plumbing

- Chunked awake decoding with the cache matches a cache-free forward.
- With naps bypassed: zero mismatches against the base model.
- With naps on: zero change in entries for layers 0–12 and in the prefix.
- Measure tokens per second and peak memory for one nap on the 6 GB card. Every later estimate depends on this number.

### Rung 1. No training: does a rewritten note help recall of that note?

Planted-fact test. Each item is a made-up fact, then distractor text, then a question whose answer is a single token.

```
[window A: ... "The access code for the Verrin archive is 7." ...]
[windows of unrelated text]
"Question: What is the access code for the Verrin archive? Answer:"
```

The delay is tuned on development items so the plain model is right about half the time.

| Arm | What is rewritten | Extra passes | Tests |
|---|---|---:|---|
| Baseline | nothing | 0 | |
| **Nap on the fact window** | window A | 1 | the hypothesis |
| Nap on a distractor window | another window | 1 | "any rewrite helps" / "extra compute helps" |
| Random edit, same size per token, head and layer | window A | 0 | "any perturbation of the right entries helps" |
| Channel-wise rescale of old entries | window A | 0 | "a cheap edit does the same" (the step-size lesson) |
| Undamped loop as writer | window A | 1 | whether damping matters for writing |

Write fraction ∈ {0.05, 0.25, 1.0}, chosen on development items, reported on held-out items.

Secondary measure: loss on the last 256 tokens of long documents with a 2,048-token prefix, on text written after the model's training cutoff.

**Expectation, stated in advance:** near zero or slightly harmful. Later layers were trained to read entries written by the plain pass, and neither sleep paper shows any effect without training.

### Rung 2. Train only the gates

Backbone frozen. Loss is next-token loss on the window after the nap. Gradients pass through the frozen reader into the gates.

The control that matters: **the same gates trained on a candidate that costs no extra passes** (the channel-wise rescale). This separates "92k trained parameters helped" from "the nap helped". The control proposed in v1, the same gates with no candidate at all, has nothing to mix and receives zero gradient; it is kept only as an identity test.

### Rung 3. A low-rank adapter active only during naps

Rank 8–16 on the attention projections of layers 12–15: 328k–655k parameters. The awake path keeps the original weights, so the bit-identical guarantee holds. Needs the writer's computation graph in memory, which may not fit on 6 GB.

### Rung 4. Three ideas from the biology of sleep

Each is an experimental result in animals or people, used here as a source of hypotheses. None is evidence that it works in a transformer.

| Finding in biology | Idea | Test | Falsified if |
|---|---|---|---|
| Cueing specific memories during sleep improves those memories and not others (Rudoy et al. 2009) | **Nap selectively**: only on the window a cue points to, or only on windows the model found surprising | two facts in two windows; nap on the cued one or a random one, equal compute | correct selection is no better than random selection |
| Synapses shrink across sleep, with the largest spared (de Vivo et al. 2017); whether this causes better memory is contested | **Cap the edit**: limit how far each value vector can move from its original size | compare with an ordinary gate tuned to the same average edit size, on target and unrelated facts | the cap gives no better trade-off between target recall and damage elsewhere |
| Replay is coordinated between a fast store and a slow store (Maingret et al. 2016) | **Interleave**: nap on an old and a recent window together | questions needing one fact from each; old+recent versus recent twice | interleaving does not beat repeating the recent window |

## Decision rules, fixed before any result

Gain = baseline loss − intervention loss, or accuracy difference on planted facts, paired on identical items.

| Rung | Continue if | Stop if |
|---|---|---|
| 0 | all identity tests pass exactly | any fail: fix before measuring anything |
| 1 | reported whatever it shows; a null still proceeds to rung 2 | |
| 2 | gain over **both** the plain model and the no-extra-pass gate control, with the paired 95% lower bound above zero and at least 0.002 nats (or the pre-set recall margin) | upper bound below 0.002 nats: stop scaling gate-only training |
| 3 | at least 0.002 nats over trained gates, lower bound above zero | otherwise report and stop |

Sample size: for a paired difference `d` with per-document standard deviation `s`, about `(2.8·s/d)²` documents. With `s = 0.02` nats that is 126 documents for 0.005 nats and 784 for 0.002. `s` is estimated on development data first. One context length is declared primary (2,048). Development and held-out halves are split by source as well as by date, and the held-out half is opened once.

## Rung 1: frozen plan for the held-out run

Written and committed before any held-out item was generated or scored. The development results it rests on are
in `results/dev/` and are summarised here only so the plan can be read on its own.

**What development showed (200 items, validation split, no training).** Change in the log-probability of the right
answer against the untouched model, at write 1.0:

| Arm | Change (nats) | 95% interval |
|---|---:|---|
| Nap on the fact's window | +0.042 | [+0.000, +0.083] |
| Nap on a fact-free window | +0.002 | [−0.001, +0.005] |
| Nap on a different fact's window | −0.023 | [−0.041, −0.005] |
| Random edit, same size | −0.006 | [−0.048, +0.036] |
| Rescale, one factor per layer | −0.016 | [−0.022, −0.010] |
| Keep direction, copy the nap's length per vector | −0.022 | [−0.049, +0.005] |
| Undamped nap | −0.030 | [−0.187, +0.108] |
| **Nap on every window, in order** | **−0.113** | [−0.175, −0.053] |

Two arms were added after the first development pass and before this plan: the per-vector length control, because
"the nap only makes those tokens louder" would have explained a selective gain, and the nap on every window,
because that is what a sleeping model actually does.

**Held-out run.** 1,000 items from the `test` split, seed 1, `experiments/config_test.json`: 8 windows, 6 facts,
confusable names, every arm at write 0.25 and 1.0. Run once.

**Primary measure.** Paired change in answer log-probability at write 1.0, 95% bootstrap interval over items.

**Claims and what would support them.**

| Claim | Supported if, at write 1.0 |
|---|---|
| A. A nap raises recall of the napped fact | nap-on-fact minus base has a lower bound above zero |
| B. That gain is specific and not explained by a cheaper edit | nap-on-fact minus each of: fact-free window, different fact's window, random, rescale, per-vector length, all have lower bounds above zero |
| C. Napping as a model would use it helps | nap-on-every-window minus base has a lower bound above zero |

Development predicts A and B borderline and C false (napping on every window lowers recall). "Sleep with no
training improves this model's memory" needs C. A and B without C would mean a nap raises the salience of whatever
was napped, which is a different and smaller thing.

**Secondary, reported but not used for the claims:** accuracy among the 20 words; the target's margin over the
best competing planted word; the same arms at write 0.25; the undamped writer.

**Sanity arms** must match base to float rounding on every item.

**Precision and hardware.** The held-out run uses a Colab T4 in half precision with the arms of each item batched,
and reads the output head in float32. Checked on the 200 development items against float32 on the same GPU: every
arm's mean change agrees within 0.0007 nats (correction, 2026-11-28: that holds at write 1.0; over all arms and writes the largest difference is 0.0011), and per-item changes correlate above 0.99 for every arm at write 0.25
and 1.0 whose effect is larger than the half-precision noise (about 0.004 nats per item). Float32 on the T4 agrees
with float32 on the GTX 1660 Ti to 4e-5 nats on every arm except the random edit, whose noise came from a
device-specific generator in that run (since changed to a CPU generator). The batched path agrees with the
batch-1 path to 7e-5 nats. `experiments/compare_runs.py` reproduces these checks from the saved files.

Whatever the held-out run shows, the next step is rung 2, as stated in the decision rules below.

## Rung 1b: frozen plan for the held-out run of the layers 14–17 nap

Written and committed before any item of this run was generated or scored. The development results it rests on are
in `FINDINGS.md`, sections 5 to 5e.

**What is being tested.** No training. After every 256-token window, re-run layers 14–17 over the window with two
half-steps each, carry the result up through layers 18–27, and replace the stored keys and values of layers 15–27
for that window with what those layers now write (write 1.0, windows napped in reading order, each against the
already-rewritten history). `experiments/ablate.py`, configuration `nap14-17`, arm `nap_all`.

**How it was chosen.** On template A development items only: 23 variants on seed 1, then seed 2 (where layers 14–17
were first tried), then seed 3 with the claim stated in advance. Template B was added afterwards and looked at on
500 development items (seeds 5 and 6) with no change to the method.

**Items.** `--split test` (WikiText-2 test text, the held-out half of the name set), 8 windows, 6 facts, confusable
names, as in rung 1.

| Set | Template | Seed | Items |
|---|---|---:|---:|
| 1 | A (`The code word for the {name} archive is {word}.`) | 2 | 1,000 |
| 2 | B (`{name} keeps a {word} in the locked room.`) | 3 | 1,000 |

Test seed 1, template A, was used by the rung-1 held-out run and is not reused. Run once.

**Arms.** `--configs heldout`: `nap14-17`; its three size-matched controls (`nap14-17_random`, `nap14-17_renorm`,
`nap14-17_rescale`); `default` (layers 12–15, the rung-1 design) and `nap15-18` for reading. Each on every window
and on the fact's window alone.

**Primary measure.** Paired change in answer log-probability, nap on every window, 95% bootstrap interval over items.

**Claims and what would support them.**

| Claim | Supported if the lower bound is above zero for |
|---|---|
| H1. On template A the nap raises recall | `nap14-17` minus the untouched model, set 1 |
| H2. On template A that is not an edit-size effect | `nap14-17` minus each of the three controls, set 1 |
| H3. On template B the nap raises recall | `nap14-17` minus the untouched model, set 2 |
| H4. On template B that is not an edit-size effect | `nap14-17` minus each of the three controls, set 2 |

"A training-free nap after every window improves recall of planted facts" needs H1 to H4. H1 and H2 without H3 and
H4 would mean the effect is tied to one sentence shape.

Development predicts all four hold, with the gain on template B about a third of the gain on template A
(+0.047 against +0.078 and +0.124), and accuracy up by 3 to 4 points on both.

**Secondary, reported but not used for the claims:** accuracy among the 20 words; margin over the best other
planted word; the split by the window that holds the fact; every arm on the fact's window alone; `default` and
`nap15-18`.

**Not claimed whatever the outcome:** that keys carry the gain, that layers 12–15 hurt, or that a nap on a single
window helps beyond a length-only edit. Development showed each of these on template A and not on template B.

**Precision and hardware.** Colab T4, half precision, final norm and output head in float32, as validated for rung 1.
`tests/test_ablate.py` (float32) must pass on the VM before the run.

## What this will not do

- It will not raise scores on short questions. A 30-token question ends before the first nap, and the awake path is identical to the base model.
- It gives the model no permanent knowledge. The rewritten notes live in the context and vanish with it.
- It is not Paper A. Paper A recurs the full stack from the top output, with attention residuals, a gate after every pass, bidirectional attention and end-to-end training from scratch. A null here says nothing about that method.

## Which model

Checked against model cards and `config.json` files on 2026-11-28. The method needs an ordinary per-layer KV cache at every layer.

| Model | Fits the method? | Why |
|---|---|---|
| **Qwen3-0.6B-Base** | **yes: first choice** | plain transformer, 28 layers, pretrained at 32k context, Apache-2.0, 2.4 GB in float32; strongest plain base model under 1B in Qwen's own comparison (MMLU 52.8 against 26.3 for Gemma-3-1B) |
| Qwen3-1.7B-Base | yes, needs a 16 GB GPU | same architecture and code path, so a clean scale-up check |
| Granite-4.0-350M / 1B base | yes | a different family that is still all-attention with a 32k / 128k context; has residual multipliers the hooks must respect |
| Qwen3.5-0.8B-Base | no | 18 of its 24 layers are linear-attention layers with a recurrent state and no KV cache |
| Gemma 3 / 4 small | partly / no | most layers attend only within a 512-token sliding window, so a rewritten chunk is visible through few layers; Gemma 4 shares KV across layers |
| LFM2.5 / LFM3, Jet-Nemotron | no | convolution or linear-attention hybrids |
| Ouro-1.4B | no | looped weights; usable only as a reference for trained recurrence |

Qwen 3.6, 3.7 and 3.8 have no open model under 2B. No weights from either sleep paper are published, so there is no trained sleeper to use as a positive control.

## Hardware and cost

GTX 1660 Ti, 6 GB, float32 only. Unmeasured estimates from the review: one nap adds 20 block calls per window on top of 28; four conditions on 256 documents of 2,048 tokens is roughly 1–6 hours; a one-million-token gate-training pilot roughly 3–11 hours. Rung 0 replaces these with measurements. A comparison against plain Qwen3-1.7B does not fit on this card in float32 and needs a larger GPU.

## What the review changed from v1

| v1 | Problem found | v2 |
|---|---|---|
| "Nobody has tried sleep on a frozen model" | Bottlenecked Transformers does, with a separate adapter; Paper B fine-tunes pretrained models | Gap restated narrowly |
| "Rewrite K/V for layers 12–27" | Unclear which call writes; layer 12 cannot change | Entries rebuilt from the refined entering state: layers 13–27 |
| Nap reads the live cache | The cache appends; the window would be seen twice | Immutable prefix, scratch capture, out-of-place commit |
| Control: same gates, no extra passes | New equals old, so zero gradient | Gates trained on a zero-cost candidate |
| Gate initialised to "keep old" | No gradient at the start; cannot guarantee exact identity | Explicit bypass; 5% initial write |
| First test: loss on later windows | Cannot tell better memory from other effects | Planted-fact recall with a distractor-rewrite arm first; loss second |
| Adapter "1–2M parameters" | Miscounted | 328k–655k |
| No thresholds | | Numeric go/no-go and sample sizes fixed in advance |
