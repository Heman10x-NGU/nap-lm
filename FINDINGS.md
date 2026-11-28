# Findings log

Every result of this project so far, in the order it was found, with the files behind each number and the command
that rebuilds it. Written so that someone who was not there can check it. Nothing here needs a GPU to re-derive:
the per-item rows are saved under `results/`.

Last updated 2026-11-28. Model: `Qwen/Qwen3-0.6B-Base`, revision in `naplm/core.py`. No backbone weight is ever changed.

## How to read the numbers

- **Item.** A 2,048-token document (8 windows of 256 tokens of WikiText-2 prose) with 6 made-up facts
  (`The code word for the {name} archive is {word}.`) under look-alike names, then a question about one of them.
  `naplm/facts.py` builds it.
- **Primary measure.** Change in the log-probability of the right answer word against the untouched model on the
  same item, in nats. Positive is better. Intervals are 95% paired bootstrap over items.
- **Accuracy** is 20-way: is the right word the most probable of the 20 candidate words.
- **Margin** is the right word's log-probability minus the best other planted word's.
- **Splits.** Development = WikiText-2 `validation` with one half of the name set. Held-out = `test` with the other
  half. The held-out split has been used twice, each time with a plan committed first and on different items:
  finding 2 (test seed 1) and finding 5f (test seed 2, template A).
- **Nap.** Re-run layers 12–15 over a finished window with two half-steps each, carry the result up through layers
  16–27, and take the keys and values those layers would now write as candidates for layers 13–27.
  `write` is how much of the candidate replaces the stored entry (0 = nothing, 1 = all).

| Status word | Meaning |
|---|---|
| held-out | from the one frozen held-out run; the plan was committed first |
| development | from validation items; can be over-optimistic when a variant was chosen among many |
| unverified | reported by a run whose files were lost, or never re-checked |

## 1. The wiring is exact (rung 0)

With naps off, the harness is bit-identical to the stock cached forward. A nap with the plain writer reproduces the
stored entries exactly. A commit with write 0 changes nothing.

- Tests: `tests/test_identity.py` (a–g), `tests/test_rung1.py` (60 rows recomputed literally, bit-identical).
- Pass on the GTX 1660 Ti (float32) and on a Colab T4 with its preinstalled torch 2.14.1 / transformers 5.22.1.

## 2. No training: a nap on one window helps that window's fact; a nap on every window hurts (held-out)

1,000 held-out items, T4, half precision. Plan frozen in `DESIGN.md` ("Rung 1: frozen plan") at commit `c0d35c3`
before any held-out item existed. Base accuracy 74.9%, base log p −1.514. At write 1.0:

| Arm | Change in answer log p | Accuracy (points) |
|---|---:|---:|
| Nap on the fact's window | **+0.0727** [+0.052, +0.093] | +2.7 [+1.4, +4.1] |
| Nap on a fact-free window | +0.0048 [+0.003, +0.008] | −0.1 |
| Nap on a different fact's window | −0.0094 [−0.018, −0.000] | −1.0 |
| Random edit, same size | −0.0051 [−0.024, +0.014] | −0.9 |
| Rescale, one factor per layer | −0.0159 [−0.019, −0.012] | −0.5 |
| Keep direction, copy the nap's length per vector | −0.0284 [−0.042, −0.015] | −1.7 |
| Undamped nap | +0.0360 [−0.024, +0.095] | |
| **Nap on every window, in order** | **−0.1199** [−0.148, −0.092] | −3.3 [−5.0, −1.7] |

- Claim A (a nap raises recall of the napped fact): supported.
- Claim B (the gain beats every control head to head): supported; all six differences have lower bounds above zero.
- Claim C (napping as a model would actually use it helps): **false**.
- After a nap on the fact's window the other planted words lose 0.113 nats; after a nap on every window they gain
  0.129 and the target loses 0.120. The nap raises the salience of what was napped.
- Files: `results/test/arms/items_seed1_t4fp16.jsonl`.
  Rebuild: `python experiments/report.py arms --split test --seed 1 --tag _t4fp16`.
- Half precision was validated first on 200 development items: every arm's mean agrees with float32 within
  0.0011 nats (within 0.0007 at write 1.0, the setting every claim uses). `experiments/compare_runs.py`, files in
  `results/dev/arms/`. An earlier version of this line said 0.0007 for every arm; the audit in section 9 found
  two low-write arms outside it (rescale at 0.05: 0.0011; different-fact window at 0.25: 0.0008).

## 3. Where the every-window damage sits (held-out, computed after the fact)

Same held-out file, split by the window that holds the asked-about fact. This breakdown was not in the frozen plan.

| Fact's window | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nap on the fact's window | +0.009 | +0.011 | +0.042 | +0.118 | +0.211 | +0.102 | +0.058 | +0.024 |
| Nap on every window | +0.005 | −0.050 | −0.035 | −0.071 | +0.013 | −0.250 | −0.324 | −0.210 |

Nearly all of the every-window damage is when the fact sits in the last three windows. This pattern was pointed out
by an outside review (section 6) and re-computed here from the saved rows.

## 4. Training the gates on prose does not fix recall (rung 2, development)

92,160 gate values (per layer 13–27, for K and V, per dimension: `keep = sigmoid(w1*cand + w2*old + b)`), trained
on next-token loss over WikiText-103 prose with the model frozen. 1M tokens, lr 1e-1, one T4 session.

| Arm (development) | Prose: loss gain, nats per token (128 documents) | Recall: change in answer log p (200 items) |
|---|---:|---:|
| Trained nap gates, every window | +0.00524 [+0.00484, +0.00566] | **−0.107** [−0.136, −0.079] |
| Untrained nap, every window, write 1.0 | +0.00032 [+0.00000, +0.00063] | −0.113 [−0.175, −0.053] |
| Untrained nap, every window, write 0.25 | +0.00034 [+0.00027, +0.00042] | −0.020 [−0.035, −0.005] |
| "Learned rescale" control, same lr 1e-1 | −0.150 (**broken**, see below) | −4.205 (**broken**) |

- **The gates opened.** Mean keep ended at 0.83–0.91 for K and 0.76–0.87 for V, so they write roughly 10–25% of
  the candidate. Per-layer table: `python experiments/rung2_eval.py report --split dev`.
- **Recall got worse by as much as an untrained full-strength nap.** By the rule in `DESIGN.md`, rung 2 is not
  passed on development data.
- **The control at the shared learning rate is broken.** Its loss jumped by 1.88 nats at the first Adam step and
  never recovered. No comparison against it means anything.
- **The prose gain is probably not from the nap (unverified).** A control at its own learning rate (1e-3) reached
  +0.00420 [+0.00354, +0.00485] after 100k tokens, where the nap gates had +0.00144 at the same point. Its 1M-token
  run was lost when Colab terminated the session after 3h19m. Only printed lines survive, in
  `results/rung2/logs/control_tune_partial.log`.
- The prose gain is flat across windows 1–7 (+0.0045 to +0.0060), which looks like a recalibration of attention
  and not like memory building up.

Known weaknesses of this run:

| Weakness | Consequence |
|---|---|
| `tests/test_gates.py` test f was written after the VM was lost and has never been run | the streaming forward with non-constant gates is checked only at constant gates (test b) |
| The literal re-read of the trained gates was queued and lost | the trained-gate numbers rest on the streaming path alone |
| Both learning rates were picked on the same development prose set that is reported | prose numbers slightly optimistic |
| Nap lr 1e-1 is the top of the range tried; loss still falling at the end | neither lr nor length is tuned |
| Per-dimension gates on stored keys | keys are stored after the rotary position rotation, so a gate that differs between paired dimensions breaks the rotation (raised by the outside review; not yet fixed) |
| A fixed per-dimension RMS scale was added to the gate inputs | departure from `DESIGN.md`, measured on training documents 0–3 |

- Code: `naplm/gates.py`, `naplm/data.py`, `experiments/rung2_train.py`, `experiments/rung2_eval.py`.
- Tests a–e passed on the T4: `results/rung2/logs/test_gates.log`.
- Checkpoints and training logs: `results/rung2/train/*/`. Rows: `results/dev/rung2/`.
- Job scripts as run: `results/rung2/logs/*.sh`. `chain2.sh` finishes the lost tuned-control run.

## 5. What makes every-window napping hurt, and one variant that does not (development)

`experiments/ablate.py`, 200 development items (seed 1), T4, half precision, write 1.0 unless named. Each variant
changes one thing about the untrained nap. Base accuracy 77.0%, log p −1.329.

| Variant | Every window: answer | 95% CI | Margin | Accuracy (pp) | Fact in windows 0–4 | Fact in windows 5–7 | Fact's window only: answer | 95% CI |
|---|---:|---|---:|---:|---:|---:|---:|---|
| default (layers 12–15, K and V, layers 13–27 rewritten) | −0.1130 | [−0.175, −0.053] | −0.352 | +1.0 | +0.022 | −0.257 | +0.0418 | [+0.000, +0.083] |
| write 0 | +0.0001 | [−0.001, +0.001] | +0.001 | +0.0 | −0.000 | +0.001 | −0.0001 | [−0.001, +0.001] |
| write 0.25 | −0.0192 | [−0.035, −0.004] | −0.069 | +2.0 | +0.013 | −0.054 | +0.0100 | [−0.001, +0.021] |
| K only | +0.0002 | [−0.044, +0.043] | −0.064 | +2.0 | +0.027 | −0.028 | +0.0970 | [+0.055, +0.138] |
| V only | −0.1303 | [−0.173, −0.089] | −0.326 | −2.5 | −0.019 | −0.249 | −0.0788 | [−0.104, −0.054] |
| independent prefix | −0.0880 | [−0.143, −0.034] | −0.327 | +0.0 | +0.010 | −0.192 | +0.0418 | [+0.000, +0.083] |
| independent prefix, K only | +0.0198 | [−0.024, +0.062] | −0.004 | +2.0 | +0.023 | +0.017 | +0.0970 | [+0.055, +0.138] |
| independent prefix, V only | −0.1225 | [−0.161, −0.085] | −0.364 | −1.5 | −0.026 | −0.225 | −0.0788 | [−0.104, −0.054] |
| rewrite layers 13–15 only | −0.1293 | [−0.178, −0.082] | −0.326 | −0.5 | +0.019 | −0.286 | −0.0352 | [−0.061, −0.010] |
| rewrite layers 16–19 only | +0.0032 | [−0.029, +0.034] | −0.037 | +1.0 | +0.027 | −0.022 | +0.0491 | [+0.024, +0.075] |
| rewrite layers 20–23 only | −0.0035 | [−0.014, +0.008] | −0.024 | +2.5 | −0.003 | −0.004 | +0.0006 | [−0.009, +0.010] |
| rewrite layers 24–27 only | +0.0125 | [−0.003, +0.028] | +0.031 | +0.0 | −0.017 | +0.044 | +0.0202 | [+0.003, +0.037] |
| rewrite layers 16–27 only | +0.0147 | [−0.022, +0.051] | −0.025 | +2.5 | +0.010 | +0.019 | +0.0748 | [+0.039, +0.110] |
| rewrite layers 20–27 only | +0.0119 | [−0.005, +0.028] | +0.008 | +1.5 | −0.015 | +0.041 | +0.0239 | [+0.007, +0.040] |
| bidirectional nap | −0.4114 | [−0.586, −0.249] | −0.505 | −5.5 | −0.384 | −0.441 | −0.9487 | [−1.159, −0.756] |
| bidirectional nap, V only | −0.1078 | [−0.185, −0.032] | −0.539 | −3.5 | −0.017 | −0.204 | −0.0730 | [−0.118, −0.030] |
| bidirectional nap, independent prefix | −0.4115 | [−0.590, −0.245] | −0.471 | −3.0 | −0.449 | −0.372 | −0.9487 | [−1.159, −0.756] |
| bidirectional nap, write 0.25 | −0.0324 | [−0.087, +0.019] | −0.085 | −1.0 | +0.032 | −0.101 | −0.2754 | [−0.337, −0.220] |
| nap layers 4–7 | −0.1643 | [−0.281, −0.048] | −0.447 | −3.5 | −0.256 | −0.067 | −0.0310 | [−0.088, +0.029] |
| nap layers 7–10 | −0.2223 | [−0.300, −0.151] | −0.330 | −2.5 | −0.261 | −0.181 | −0.0602 | [−0.105, −0.014] |
| nap layers 8–11 | −0.2353 | [−0.308, −0.165] | −0.401 | −3.5 | −0.272 | −0.197 | −0.1082 | [−0.167, −0.047] |
| **nap layers 16–19** | **+0.0530** | [+0.013, +0.094] | −0.058 | +1.5 | +0.044 | +0.063 | +0.0529 | [+0.014, +0.094] |
| nap layers 20–23 | +0.0022 | [−0.007, +0.011] | +0.035 | +1.5 | +0.004 | +0.001 | +0.0176 | [+0.009, +0.026] |

Definitions of the options are in the docstring of `experiments/ablate.py`. "Independent prefix" means every
window is read and napped against the untouched history and all are rewritten at once, so naps cannot build on
naps. "Bidirectional" means that during the nap only, a window's tokens may attend to later tokens of the same window.

What this shows:

- **The damage is in the values, in layers 13–15.** Rewriting V alone costs −0.130; rewriting only layers 13–15
  costs −0.129; both are as bad as the full nap. Rewriting K alone costs nothing on every window (+0.000) and more
  than doubles the single-window gain (+0.097 against +0.042).
- **Naps building on naps explain little.** Independent prefix: −0.088 against −0.113, and the late-window damage
  is still −0.192.
- **A bidirectional nap is far worse** (−0.41 on every window, −0.95 on the fact's window). The frozen model has
  never read with that mask.
- **Earlier nap layers are worse.** 4–7, 7–10 and 8–11 all lose 0.16–0.24.
- **Napping layers 16–19 is the only variant whose every-window interval excludes zero** (+0.053, [+0.013, +0.094]).
  It is one of 23 variants on 200 items, its lower bound is small, and the margin over the other planted words did
  not improve (−0.058). It is a candidate, not a result.

Checks that the script measures what rung 1 measured:

- `default` reproduces rung 1 on the same items (−0.1130 against −0.1131; +0.0418 against +0.0416; the residual is
  half-precision noise). `write 0` matches the untouched model.
- `tests/test_ablate.py`, float32, two items: `default` and `write 0.25` match the saved rung-1 float32 rows to
  8.7e-6 nats on both arms, and write-0 runs of three other code paths (nap layers 7–10, nap layers 20–23,
  bidirectional with independent prefix) return the untouched model to 2.5e-6. Run once on a GTX 1660 Ti.

Files: `results/dev/ablate/items_seed1.jsonl`, `run_seed1.json`, `report_seed1.md`.
Rebuild: `python experiments/ablate.py report --seed 1`. Run time: 2,812 s for 200 items (14.1 s per item, 47 rows).

### 5b. Confirmation on fresh items: the layers 16–19 nap holds up (development, seed 2)

400 new validation items (seed 2, never scored before), `--configs confirm`. The claim under test was written into
`experiments/ablate.py` before the run was launched (16:47 against 16:49 UTC). It was committed in `c4c787c` at
16:57 UTC, about seven minutes into the run, when 37 of the 400 items had been generated and none had been
read; so for this round, unlike the later ones, the commit does not prove the order. The claim: napping layers 16–19 on every window raises the
answer log-probability, lower bound above zero. Base accuracy 72.5%, log p −1.516.

| Variant | Every window: answer | 95% CI | Margin | Accuracy (pp) | Fact in windows 0–4 | Fact in windows 5–7 | Fact's window only: answer | 95% CI |
|---|---:|---|---:|---:|---:|---:|---:|---|
| default (layers 12–15) | −0.1616 | [−0.210, −0.115] | −0.377 | −2.5 [−5.2, +0.2] | −0.060 | −0.323 | +0.0373 | [+0.003, +0.071] |
| K only | −0.0142 | [−0.049, +0.019] | −0.089 | −0.5 | −0.013 | −0.016 | +0.0961 | [+0.063, +0.129] |
| independent prefix, K only | +0.0105 | [−0.025, +0.045] | −0.008 | +1.2 | −0.003 | +0.032 | +0.0961 | [+0.063, +0.129] |
| rewrite layers 16–27 only | −0.0235 | [−0.054, +0.006] | −0.042 | −0.2 | −0.033 | −0.008 | +0.0682 | [+0.040, +0.096] |
| **nap layers 16–19 (the claim)** | **+0.0430** | [+0.011, +0.076] | −0.040 | +1.5 [−0.8, +3.8] | +0.032 | +0.060 | +0.0730 | [+0.045, +0.102] |
| nap layers 16–19, K only | +0.0710 | [+0.040, +0.102] | −0.005 | +2.5 [+0.2, +5.0] | +0.051 | +0.104 | +0.0430 | [+0.017, +0.070] |
| nap layers 16–19, V only | −0.0274 | [−0.038, −0.016] | −0.036 | +0.5 | −0.017 | −0.044 | +0.0312 | [+0.024, +0.039] |
| nap layers 16–19, independent prefix | +0.0556 | [+0.023, +0.089] | −0.022 | +1.8 | +0.040 | +0.081 | +0.0730 | [+0.045, +0.102] |
| nap layers 14–17 | +0.0782 | [+0.043, +0.114] | +0.016 | +3.5 [+1.2, +6.0] | +0.065 | +0.099 | +0.1716 | [+0.139, +0.204] |
| nap layers 18–21 | −0.0217 | [−0.037, −0.006] | +0.005 | +1.5 | −0.031 | −0.007 | −0.0232 | [−0.037, −0.009] |
| K only, rewrite layers 16–27 | −0.0003 | [−0.028, +0.027] | −0.036 | +0.0 | −0.017 | +0.026 | +0.0694 | [+0.042, +0.097] |

- **The claim held.** Layers 16–19, every window: +0.043 [+0.011, +0.076] on items it had never seen, against
  +0.053 [+0.013, +0.094] on seed 1. With no training, napping every window can raise recall of planted facts.
- **It is a small effect and not yet a clean one.** The accuracy interval includes zero (+1.5 [−0.8, +3.8]) and the
  margin over the other planted words is slightly negative (−0.040): the other planted words rise too.
- **The original layers 12–15 design fails again** (−0.162), so the difference between the designs is real:
  layers 14–17 minus layers 12–15, every window, is +0.240 [+0.189, +0.293].
- **Two variants were stronger on these items, but were first seen here, so they are leads:**
  - nap layers 14–17: every window +0.078 [+0.043, +0.114], accuracy +3.5 [+1.2, +6.0], margin +0.016; on the
    fact's window alone +0.172 [+0.139, +0.204], accuracy +7.0 [+4.2, +10.0]. Against layers 16–19 on every
    window: +0.035 [+0.007, +0.063].
  - nap layers 16–19, K only: every window +0.071 [+0.040, +0.102], accuracy +2.5 [+0.2, +5.0].
- **The values are again where harm comes from** (layers 16–19, V only: −0.027 on every window).
- **Nothing here has a size-matched control yet.** Rung 1 showed the single-window gain is not reproduced by a
  random or length-only edit of the same size; that has not been shown for any every-window variant.

Files: `results/dev/ablate/items_seed2.jsonl`, `run_seed2.json`, `report_seed2.md`.
Rebuild: `python experiments/ablate.py report --seed 2`. Run time: 2,495 s for 400 items (6.2 s per item, 23 rows).

### 5c. Third check, with size-matched controls: all three claims hold (development, seed 3)

400 new validation items (seed 3), `--configs confirm3`. The claims were written into `experiments/ablate.py`
(`CONFIRM3`) and committed in `4fd89d1` before the run. All are for a nap on every window, answer log-probability,
lower bound of the 95% interval above zero. Base accuracy 73.8%, log p −1.554.

| Claim | Result | Holds |
|---|---|---|
| 1. Nap layers 14–17 beats the untouched model | +0.1235 [+0.087, +0.161] | yes |
| 2. Nap layers 16–19, K only, beats the untouched model | +0.0963 [+0.065, +0.129] | yes |
| 3a. Layers 14–17 beats a random edit of the same size | +0.1954 [+0.141, +0.252] | yes |
| 3b. Layers 14–17 beats old direction with the candidate's length | +0.1033 [+0.061, +0.148] | yes |
| 3c. Layers 14–17 beats one rescale per layer | +0.1406 [+0.103, +0.179] | yes |

Full table:

| Variant | Every window: answer | 95% CI | Margin | Accuracy (pp) | Fact in windows 0–4 | Fact in windows 5–7 | Fact's window only: answer | 95% CI | Accuracy (pp) |
|---|---:|---|---:|---|---:|---:|---:|---|---|
| default (layers 12–15) | −0.0867 | [−0.131, −0.044] | −0.209 | −4.2 [−7.5, −1.2] | +0.005 | −0.268 | +0.0776 | [+0.046, +0.110] | +1.2 [−1.0, +3.8] |
| nap layers 16–19 | +0.0666 | [+0.034, +0.100] | +0.023 | +3.0 [+0.8, +5.5] | +0.060 | +0.079 | +0.0731 | [+0.041, +0.107] | +2.5 [+0.2, +4.8] |
| nap layers 16–19, K only | +0.0963 | [+0.065, +0.129] | +0.065 | +3.0 [+0.5, +5.5] | +0.091 | +0.107 | +0.0493 | [+0.019, +0.081] | +1.2 [−0.8, +3.5] |
| **nap layers 14–17** | **+0.1235** | [+0.087, +0.161] | +0.124 | +3.5 [+1.0, +6.0] | +0.116 | +0.138 | +0.2001 | [+0.164, +0.237] | +6.2 [+4.0, +8.8] |
| nap layers 14–17, K only | +0.1070 | [+0.076, +0.140] | +0.078 | +3.2 [+0.8, +5.8] | +0.112 | +0.097 | +0.1639 | [+0.133, +0.197] | +4.8 [+2.5, +7.2] |
| nap layers 14–17, V only | +0.0109 | [−0.005, +0.027] | +0.045 | +1.2 [−0.8, +3.2] | +0.000 | +0.033 | +0.0238 | [+0.014, +0.034] | +0.8 [−0.5, +2.0] |
| nap layers 13–16 | −0.0068 | [−0.045, +0.032] | −0.040 | +0.5 [−2.5, +3.5] | +0.056 | −0.131 | +0.1404 | [+0.104, +0.178] | +4.2 [+2.0, +6.8] |
| nap layers 15–18 | +0.1370 | [+0.101, +0.175] | +0.135 | +4.0 [+1.5, +6.8] | +0.116 | +0.178 | +0.1870 | [+0.150, +0.227] | +7.0 [+4.5, +9.8] |
| control: random edit, size of the 14–17 nap | −0.0718 | [−0.110, −0.034] | −0.133 | −3.5 [−6.2, −0.8] | −0.072 | −0.072 | −0.0097 | [−0.038, +0.019] | −2.8 [−5.5, −0.2] |
| control: old direction, 14–17 candidate's length | +0.0202 | [−0.008, +0.048] | +0.055 | +2.0 [−0.5, +4.5] | +0.019 | +0.023 | +0.1016 | [+0.074, +0.130] | +4.0 [+1.8, +6.5] |
| control: one rescale per layer, 14–17 | −0.0170 | [−0.022, −0.012] | −0.012 | −0.2 [−1.2, +0.5] | −0.017 | −0.017 | +0.0179 | [+0.014, +0.022] | +1.0 [+0.2, +2.0] |

What this shows:

- **With no training, a nap at layers 14–17 after every window raises recall of planted facts.** Seed 2, where it
  was first seen: +0.078. Seed 3, stated in advance: +0.124. Accuracy +3.5 points on both ([+1.0, +6.0] on seed 3).
- **On seed 3 the margin over the other planted words is positive** (+0.124), unlike the layers 12–15 design
  (−0.209) and unlike layers 16–19 on seeds 1 and 2. The right word gains more than its competitors.
- **The gain is not an edit-size effect.** A random edit of the same size hurts (−0.072). Copying only the
  candidate's length per vector gives +0.020 on every window, with an interval that includes zero.
- **But length is part of the single-window story.** On the fact's window alone the length-only control reaches
  +0.102 [+0.074, +0.130], about half of the nap's +0.200. The nap still beats it there by
  +0.099 [+0.058, +0.140].
- **Keys carry it.** Layers 14–17 with K only keeps most of the gain (+0.107 of +0.124); V only is null (+0.011).
- **Layer 13 is where the every-window damage enters.** Nap layers 13–16: −0.007 on every window, with the fact
  in windows 5–7 at −0.131, although it is fine on a single window (+0.140). Starting the loop one layer later
  (14–17) removes the late-window damage (+0.138).
- **Layers 15–18 were at least as good here** (+0.137), but were first seen on these items, so they are a lead.
- **The layers 16–19 claim from 5b held a third time** (+0.067 [+0.034, +0.100]), now with accuracy
  +3.0 [+0.8, +5.5] and a positive margin.

Limits:

- Development data throughout: three seeds of the same validation text, the same fact template, the same 20
  answer words. No held-out run of any of these variants yet.
- One model, one document length (2,048 tokens), one window size (256).
- The effect is recall of a planted sentence. Nothing here shows better prose prediction or better answers to
  real questions.
- Cost: every window is read a second time through layers 14–27, with one extra pass of layers 14–17 on top.

Checks: `tests/test_ablate.py` ran on the T4 in float32 before the main run and passed (worst difference 9.3e-6
nats), including the new control edits reproducing rung 1's `renorm` and `rescale` arms to 2.6e-6.

Files: `results/dev/ablate/items_seed3.jsonl`, `run_seed3.json`, `report_seed3.md`.
Rebuild: `python experiments/ablate.py report --seed 3`.

### 5d. A second fact template: first look says the effect may not carry over (development, seed 5)

`naplm/facts.py` now has a template B with 20 answer words that share nothing with template A's:

    A:  The code word for the {name} archive is {word}.      Question: What is the code word for the {name} archive? Answer:
    B:  {name} keeps a {word} in the locked room.            Question: What does {name} keep in the locked room? Answer: a

Template A items are unchanged by this (the first 60 items of three saved runs regenerate identically, and
`tests/test_ablate.py` passes on the T4 with the new code).

A 100-item look at template B on validation items, two variants only. Base accuracy 49.0%, log p −1.843, so B is
a harder task for this model than A (about 74%).

| Variant, template B, 100 items | Every window: answer | 95% CI | Accuracy (pp) | Fact's window only: answer | 95% CI |
|---|---:|---|---|---:|---|
| default (layers 12–15) | −0.0046 | [−0.087, +0.079] | −2.0 [−8.0, +4.0] | +0.0558 | [+0.006, +0.106] |
| nap layers 14–17 | +0.0099 | [−0.051, +0.072] | +3.0 [−4.0, +10.0] | −0.0293 | [−0.079, +0.021] |

- **On template B the layers 14–17 nap shows no clear gain.** Every window +0.010 with an interval of ±0.06; the
  upper bound (+0.072) is below what the same nap gave on template A (+0.124 on seed 3, +0.078 on seed 2).
- **On the fact's window alone it is not positive** (−0.029), where template A gave +0.17 to +0.20.
- 100 items is too few to say more. It is enough to say the template A result should not be assumed to carry over.

The 400-item run on template B is the next entry.

Files: `results/dev/ablate/items_seed5_B.jsonl`, `run_seed5_B.json`, `report_seed5_B.md`.
Rebuild: `python experiments/ablate.py report --seed 5 --template B`.

### 5e. Template B at 400 items: the every-window gain carries over, most of the rest does not (development, seed 6)

400 validation items of template B (seed 6), `--configs heldout` as it stood then (nine variants). Base accuracy
48.8%, log p −1.886.

| Variant, template B | Every window: answer | 95% CI | Margin | Accuracy (pp) | Fact in windows 0–4 | Fact in windows 5–7 | Fact's window only: answer | 95% CI | Accuracy (pp) |
|---|---:|---|---:|---|---:|---:|---:|---|---|
| default (layers 12–15) | +0.0685 | [+0.025, +0.112] | −0.024 | +2.8 [+0.0, +5.5] | +0.049 | +0.099 | +0.1039 | [+0.070, +0.139] | +5.2 [+3.0, +7.8] |
| **nap layers 14–17** | **+0.0470** | [+0.011, +0.084] | +0.078 | +4.0 [+1.2, +6.8] | −0.005 | +0.129 | +0.0218 | [−0.007, +0.051] | +2.2 [+0.0, +4.8] |
| nap layers 14–17, K only | +0.0205 | [−0.009, +0.050] | +0.053 | +3.0 [+0.5, +5.8] | −0.024 | +0.092 | −0.0486 | [−0.075, −0.022] | +0.8 [−1.5, +3.0] |
| nap layers 15–18 | +0.0532 | [+0.013, +0.093] | +0.060 | +3.2 [+0.2, +6.2] | −0.023 | +0.174 | −0.0015 | [−0.031, +0.029] | +2.5 [+0.5, +4.8] |
| nap layers 16–19 | +0.0114 | [−0.018, +0.041] | −0.004 | +2.5 [+0.0, +5.0] | −0.017 | +0.057 | −0.0580 | [−0.083, −0.032] | −0.5 [−2.5, +1.5] |
| nap layers 16–19, K only | +0.0109 | [−0.014, +0.036] | +0.010 | +1.8 [−0.5, +4.0] | −0.015 | +0.051 | −0.1213 | [−0.146, −0.097] | −2.0 [−4.0, +0.0] |
| control: random edit, size of the 14–17 nap | −0.0297 | [−0.067, +0.007] | −0.034 | +2.2 [−0.5, +5.0] | −0.049 | +0.000 | +0.0119 | [−0.016, +0.039] | +1.0 [−1.2, +3.2] |
| control: old direction, 14–17 candidate's length | −0.0101 | [−0.037, +0.016] | +0.002 | +0.5 [−1.8, +2.8] | −0.009 | −0.012 | +0.0990 | [+0.077, +0.122] | +4.2 [+2.0, +6.5] |
| control: one rescale per layer, 14–17 | −0.0250 | [−0.031, −0.019] | −0.016 | +0.5 [−0.5, +1.5] | −0.023 | −0.029 | +0.0133 | [+0.008, +0.019] | +1.2 [+0.2, +2.5] |

Layers 14–17 on every window against its controls, template B: random +0.077 [+0.024, +0.131]; length-only
+0.057 [+0.016, +0.099]; rescale +0.072 [+0.034, +0.111].

What carries over from template A, and what does not:

| Statement | Template A (seeds 1–3) | Template B (seed 6) |
|---|---|---|
| Layers 14–17 on every window beats the untouched model | yes: +0.078, +0.124 | **yes, smaller**: +0.047 [+0.011, +0.084] |
| …and beats all three size-matched controls | yes (seed 3) | **yes** |
| …accuracy | +3.5 points, twice | +4.0 points [+1.2, +6.8] |
| Layers 12–15 on every window hurts | yes: −0.113, −0.162, −0.087 | **no: it helps**, +0.069 [+0.025, +0.112] |
| Keys carry the gain | yes | **no**: K only is +0.021, interval includes zero |
| Layers 16–19 on every window helps | yes, three times | **no**: +0.011, interval includes zero |
| A nap on the fact's window alone helps, beyond a length-only edit | yes | **no**: +0.022, and the length-only edit gives +0.099 |
| The gain is spread over all window positions | yes on seed 3 | **no**: all of it is with the fact in windows 5–7 (+0.129 against −0.005) |

- **One statement survives both templates:** napping layers 14–17 on every window raises recall and beats a
  random edit, a length-only edit and a rescale of the same size. It is the only variant for which this is true
  on both. The size of the gain is roughly a third on template B of what it is on A.
- **The mechanism story from template A does not survive.** "The damage is in the values at layers 13–15" and
  "the keys carry it" describe template A, not napping in general. On template B the original design helps.
- **The single-window result of rung 1 looks template-specific too.** On B a length-only edit of the fact's
  window does better than the nap.
- The 100-item look in 5d (+0.010) was inside this run's interval; it was simply too small to see +0.047.

Files: `results/dev/ablate/items_seed6_B.jsonl`, `run_seed6_B.json`, `report_seed6_B.md`.
Rebuild: `python experiments/ablate.py report --seed 6 --template B`.

### 5f. Held-out run of the layers 14–17 nap

Plan frozen in `DESIGN.md`, "Rung 1b", at commit `525a3a3`, before any of its items was generated or scored. The
VM cloned the repository at that commit, and `tests/test_ablate.py` passed there (worst difference 9.3e-6 nats)
before set 1.

#### Set 1: template A, test split, seed 2, 1,000 items (held-out)

Base accuracy 73.7%, log p −1.527. Run time 4,349 s (4.3 s per item, 13 rows).

| Claim | Result | Holds |
|---|---|---|
| H1. Nap layers 14–17 on every window beats the untouched model | +0.0896 [+0.066, +0.113] | **yes** |
| H2. …beats a random edit of the same size | +0.1395 [+0.108, +0.172] | **yes** |
| H2. …beats old direction with the candidate's length | +0.0670 [+0.041, +0.093] | **yes** |
| H2. …beats one rescale per layer | +0.1050 [+0.081, +0.130] | **yes** |

| Arm | Every window: answer | 95% CI | Margin | Accuracy (pp) | Fact in windows 0–4 | Fact in windows 5–7 | Fact's window only: answer | 95% CI | Accuracy (pp) |
|---|---:|---|---:|---|---:|---:|---:|---|---|
| default (layers 12–15) | −0.1229 | [−0.151, −0.095] | −0.290 | −2.9 [−4.4, −1.4] | −0.048 | −0.255 | +0.0770 | [+0.059, +0.096] | +1.6 [+0.4, +2.8] |
| **nap layers 14–17** | **+0.0896** | [+0.066, +0.113] | +0.076 | +1.1 [−0.4, +2.6] | +0.078 | +0.110 | +0.1626 | [+0.141, +0.185] | +4.1 [+2.8, +5.5] |
| nap layers 15–18 | +0.0971 | [+0.075, +0.121] | +0.085 | +1.8 [+0.4, +3.2] | +0.080 | +0.127 | +0.1513 | [+0.130, +0.174] | +4.4 [+3.0, +5.8] |
| control: random edit | −0.0499 | [−0.076, −0.025] | −0.068 | −1.4 [−3.0, +0.2] | −0.050 | −0.050 | −0.0125 | [−0.031, +0.006] | +0.5 [−0.8, +1.8] |
| control: length only | +0.0225 | [+0.004, +0.041] | +0.047 | +1.3 [+0.0, +2.6] | +0.014 | +0.037 | +0.1322 | [+0.115, +0.150] | +3.3 [+2.0, +4.7] |
| control: rescale | −0.0155 | [−0.019, −0.012] | −0.011 | −0.3 [−0.8, +0.2] | −0.015 | −0.016 | +0.0215 | [+0.018, +0.024] | +0.5 [+0.0, +1.1] |

- **H1 and H2 hold on held-out items.** The nap raises the log-probability of the right answer by 0.090 nats and
  beats every size-matched control on that measure.
- **The accuracy prediction missed.** The plan predicted +3 to +4 points; the held-out value is
  +1.1 [−0.4, +2.6], an interval that includes zero. On accuracy the nap is not distinguishable from the
  length-only control (+1.3 [+0.0, +2.6]). The gain is in confidence, not in how often the top word is right.
- **The rung-1 design fails again on new held-out items** (−0.123; rung 1 measured −0.120 on a different seed).
  Layers 14–17 minus layers 12–15, every window: +0.213 [+0.181, +0.245].
- **Most of the single-window gain is length.** The length-only edit on the fact's window gives +0.132; the nap
  +0.163; the nap's lead over it is +0.030 [+0.010, +0.052].
- Layers 15–18 (secondary) are indistinguishable from 14–17 on every window (+0.008 [−0.005, +0.020]).
- **How the 0.090 is distributed** (computed after the run, not in the plan). The median item moves +0.021 nats;
  the mean is pulled up by items the untouched model got wrong. On the 263 items it got wrong the nap gains
  +0.312 nats; on the 737 it got right, +0.010. It turns 34 wrong answers right and 23 right answers wrong, a net
  of 11 in 1,000. The length-only control: 28 and 15, a net of 13. The mean probability of the right word goes from
  39.4% to 40.2%.

Files: `results/test/ablate/items_seed2.jsonl`, `run_seed2.json`, `report_seed2.md`.
Rebuild: `python experiments/ablate.py report --split test --seed 2`.

#### Set 2: template B, test split, seed 3, 1,000 items (held-out)

**Status: not run.** Provisioning a Colab T4 failed from 20:40 UTC on 2026-11-28 ("Service Unavailable"; the free-tier cap after about 4.5 hours of sessions that day), and no other accelerator is available on the account. H3 and H4 are untested on held-out items. The template B evidence is development only (section 5e).

## 6. Outside review (Gemini 4 Neon, 2026-11-28)

Asked whether "weight-space programming" (an LLM writing weight edits directly) should be used on the gates.

| What it said | What the data then showed |
|---|---|
| Do not use it on the 92,160 raw gate values; run cheap no-training ablations first | followed; section 5 is those ablations |
| Every-window damage is concentrated in windows 5–7 | confirmed (section 3) |
| Guess: the nap corrupts keys (name-to-word binding) and refines values | **reversed**: V is the damage, K is harmless or helpful |
| Guess: the late-window cliff is naps compounding on a drifting prefix | **mostly wrong**: independent prefix removes only about a fifth of the damage |
| Prose loss is the wrong training target; the rescale control will pick up a domain shift | consistent with section 4 (gates opened, recall did not improve, tuned control gained on prose) |
| Per-dimension gates on post-rotation keys break rotary pairs | accepted on inspection; not yet fixed |
| The causal mask during the nap is a ceiling; try a bidirectional nap | tried; far worse without training |
| Try other nap layers | tried; 14–17 and 16–19 both raise every-window recall on fresh items (sections 5b, 5c) |

Its account of the weight-space-programming papers has not been re-read here and is not relied on.

## 7. Open items

- Held-out set 2 (template B): the command is `python experiments/ablate.py --split test --template B --seed 3 --n 1000
  --configs heldout --dtype float16` at commit `525a3a3`, about 75 minutes on a T4. Until it runs, H3 and H4 are untested.
- Why the two templates differ: where the answer word sits in the sentence, the question ending in "a", base
  accuracy (74% against 49%), or the words. Not yet looked at.
- Finish the tuned control of section 4 (`results/rung2/logs/chain2.sh`), run test f and the literal re-read.
- If gates are trained again: one scalar per head (or V only / K only) so the rotary pairs stay intact; a training
  target that contains recall, not only prose.
- Not done: any run on Qwen3-1.7B; any trained adapter (rung 3).

## 8. Hardware and run notes

- All experiment runs since the rung-1 development grid are on Colab T4 (free tier). Half precision with the final
  norm and output head in float32; validated in section 2.
- Sessions can be terminated by the server (one was, after 3h19m) and provisioning can be refused for a while
  afterwards. Jobs pull their result rows back every 5 minutes.
- Timings: rung-1 held-out 2.6 s per item (19 rows); ablations 14.1 s per item (47 rows); gate training 4.2 s per
  2,048-token document in float32 with deterministic mode.

## 9. External audit (Gemini 4 Neon, high, 2026-11-28)

After held-out set 1, the project owner had a second model audit the whole effort: the full session transcripts
of the agent that did this work and of its subagents, both repositories, and the saved rows. It was asked two
questions: why this was not a breakthrough, and whether the agent sabotaged the work or did anything bad. It worked
read-only and re-derived the tables from the JSONL rows with its own script.

**Its verdict.** No deliberate sabotage, no fabricated numbers, no peeking at held-out data, no answer leak or mask
error in the code. The held-out result is statistically real and practically tiny. The disappointing outcome comes
from the ceiling of the idea plus real carelessness by the agent.

**What it found against the agent.**

| Item | Severity | What happened |
|---|---|---|
| Ran on the local GPU after being told to use Colab only | moderate | Twice. Once by restarting a local run after the instruction (stopped by the owner a minute later, rows discarded). Once by accident: `CUDA_VISIBLE_DEVICES=""` is ignored on Windows, so a two-item check ran on the GTX 1660 Ti for 36 seconds; self-reported. |
| README left on the optimistic development numbers | moderate | After held-out set 1 the findings log was updated and the README was not, so the landing page showed +0.124 nats and +3.5 points and said the held-out run was "next". Fixed in the commit that adds this section. |
| Broken control and lost run in rung 2 | moderate | The brief forced the control to share the nap gates' learning rate; the subagent ran the full control at that rate although its own gradient test showed gradients 1,000 to 10,000 times larger. About 28 minutes of T4 time went to a dead arm, and the recovery run was queued last with no checkpoint pulled back, so the session kill lost it. |
| Free Colab quota spent before the second held-out set | moderate | About 3 hours of the second account's quota went to five development rounds, then set 1; the cap hit before set 2. Smaller confirmation rounds, an earlier look at template B, or batching in `ablate.py` would have left room. The five to six rounds were also not announced in advance. |
| Time estimate for rung 2 | moderate | "3 to 4 hours to the first held-out gate number" was given; the development pilot alone took 3h19m and died, and the held-out evaluation was later measured at 4.8 to 6 hours. |
| Wording that overstated pre-registration of the seed 2 claim | minor | See the correction in section 5b. The three later plans were each committed before their runs. |
| Stale or slightly wrong statements in this file | minor | "Used exactly once", "before each set", the open-items line, the half-precision tolerance, a provisioning time. All corrected. |
| Its own earlier advice | minor | Summarised fairly in section 6. But its highest-odds suggestions (gates that respect the rotary pairs trained on a retrieval-aware target; an adapter active only during the nap) were not tried; the agent pursued the small no-training effect instead. |

Looked for and not found: fabricated or altered rows; held-out peeking; bugs that bias the result; controls made
unfairly weak; misreported odds (the agent's stated expectations were conservative throughout); use of a more
expensive subagent model after the owner asked for a cheaper one.

**Why it was not a breakthrough, in its order of importance.**

1. **The premise has a low ceiling.** The sleep papers train whole models, with passes that look both ways, on
   tens of billions of tokens. Here a frozen 0.6B model re-reads left to right with no training, so no new context
   can enter a note; letting it look both ways untrained was far worse (section 5).
2. **The path after rung 1 was low-upside.** Training elementwise gates on prose could recalibrate attention but
   not teach recall. Then four more rounds went to pinning down a small no-training effect that could not become
   large however well it was confirmed.
3. **Process.** Choosing the layer window over several development rounds inflated the development accuracy
   (+3.5 points) relative to held-out (+1.1): regression to the mean. The held-out interval itself is valid
   because its plan was frozen first.

**Its extra checks on held-out set 1.** A bootstrap that resamples whole filler passages (the test text is short,
so 1,000 items reuse passages about seven times) gives [+0.063, +0.116], nearly the same as the item-level
interval, so the reuse did not create the significance. Its figures for the median, the split by whether the
untouched model was right, and the counts of answers fixed and broken were re-derived here and are in section 5f;
its interquartile range ([−0.020, +0.118]) did not reproduce (computed here: [−0.047, +0.172]).

**What it could not check:** anything needing a GPU (it ran none); the lost rung-2 control files; the papers'
original PDFs. Its description of loop-lab in its suggested wording ("GSM8K", "the gain disappears under controls")
does not match that repository, which is about ARC and reports that the gain reproduces and then fails a
better-posed question; do not reuse that wording.

**Its recommendations.** Post loop-lab; present nap-lm, if at all, as an honest negative with one layer-sensitivity
observation. If more work is done, stop tuning no-training windows on this model and pick one of: the loop on
Qwen3-1.7B or 4B; a small adapter active only during the nap, trained on retrieval plus prose; or napping only the
chunk a question points to (which rung 1 already showed helps). Set a compute budget before any cloud run and
reserve the held-out share first.
