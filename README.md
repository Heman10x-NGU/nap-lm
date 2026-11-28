# nap-lm

**Can a frozen language model improve its own notes by re-reading what it just read?**

Status: the wiring tests pass; the no-training test has its held-out result (below); training the gates on prose did not fix recall; a set of no-training variants has found where the damage comes from and one candidate that avoids it, which held up on two further sets of fresh items against size-matched controls. Every finding, with its files and the command that rebuilds it, is logged in [FINDINGS.md](FINDINGS.md).

## The idea in plain words

1. **A language model takes notes as it reads.** For every word-piece, each of its layers stores a small pair of vectors. When the model later needs something from earlier in the text, it does not look at the earlier words. It looks at these notes.

2. **The notes are written once, in a hurry.** The note for word 50 is made the instant word 50 arrives, before the model has seen word 51. It is never touched again.

3. **People do not work like that.** After reading a page you can pause, think it over, and tidy your notes. Animals appear to do something like this during sleep: experiments that interrupt the brain's replay of recent experience damage later memory, and experiments that cue a specific memory during sleep improve that memory and not others.

4. **Two 2026 papers gave language models a version of this**, and called it sleep. After each chunk of text, the model takes extra passes over the chunk and uses them to rewrite its notes. Text that comes later is then predicted better. One paper reports the model needing 2.39× less context to reach the same quality.

5. **Both papers train a whole model to do it.** A third trains a separate add-on network for a frozen model.

6. **This project asks the cheapest version of the question.** Take an ordinary, already-trained small model. Change none of its weights. After each chunk, let it re-run a few of its own middle layers over the chunk and blend the result into its notes. Does it then remember that chunk better?

## Results so far: no training

1,000 held-out documents of 2,048 tokens, each with six made-up facts under look-alike names, then a question about one of them. The untouched model picks the right word 74.9% of the time. The plan for this run was committed before any of its items existed ([DESIGN.md](DESIGN.md), "Rung 1: frozen plan").

Change against the untouched model on the same documents, with the rewrite applied at full strength:

| Version | Confidence in the right answer (nats) | Accuracy (points) |
|---|---:|---:|
| **Nap on the chunk holding the asked-about fact** | **+0.073** [+0.052, +0.093] | **+2.7** [+1.4, +4.1] |
| Nap on a chunk with no fact in it | +0.005 [+0.003, +0.008] | −0.1 [−0.5, +0.2] |
| Nap on a chunk holding a different fact | −0.009 [−0.018, −0.000] | −1.0 [−2.0, +0.0] |
| Random change of the same size, no extra pass | −0.005 [−0.024, +0.014] | −0.9 [−2.4, +0.6] |
| Rescale the notes, no extra pass | −0.016 [−0.019, −0.012] | −0.5 [−1.1, +0.1] |
| Keep each note's direction, copy the nap's change in length | −0.028 [−0.042, −0.015] | −1.7 [−3.0, −0.4] |
| **Nap on every chunk, in reading order** | **−0.120** [−0.148, −0.092] | **−3.3** [−5.0, −1.7] |

What this says:

- **A nap on one chunk makes that chunk's fact easier to recall.** The gain beats every control head to head, including a random change of the same size and a change of length only. It grows with the strength of the rewrite (+0.019 at a quarter strength, +0.073 at full).
- **It does so at the expense of the other facts.** After a nap on the target's chunk, the other planted words lose 0.11 nats. After a nap on a different fact's chunk, that fact's word gains and the target loses.
- **Napping on everything makes recall worse.** This is how a sleeping model would actually run, since it cannot know which chunk a later question will ask about. Every fact gets promoted, and the model becomes worse at telling which word belongs to which name.

So with no training, a nap raises how loudly a chunk speaks. It does not make the model's memory better. That is the outcome the design predicted for this step, and it is the reason the next step trains the gates that decide what to keep.

All 3,000 sanity checks (a nap that changes nothing, on every item) match the untouched model to within the rounding noise of half precision (mean absolute difference 0.005 nats, mean difference below 0.0003).

**How it was run.** A Colab T4 in half precision, 2.6 seconds per document for all 19 versions, 44 minutes in total. Half precision was checked first against full precision on 200 development documents: every arm's mean change agrees within 0.0007 nats. Per-document results are in `results/`, and `python experiments/report.py arms --split test --seed 1 --tag _t4fp16` rebuilds every number above without a GPU.

## Results so far: after the held-out run

Development data only, so read these as leads. Details and full tables are in [FINDINGS.md](FINDINGS.md).

- **Training the gates on ordinary text did not help.** 92,160 gate values trained on prose learned to write about
  a fifth of each rewrite. Prose loss improved by 0.005 nats per token; planted-fact recall got worse by 0.107 nats,
  the same as an untrained nap at full strength. A control with no nap gained nearly as much on prose, so even the
  prose gain is probably not from the nap.
- **The damage comes from rewriting the values, in layers 13–15.** Rewriting only the keys costs nothing when every
  chunk is napped (+0.000 nats) and more than doubles the gain from napping a single chunk (+0.097 against +0.042).
- **Letting the nap look both ways inside a chunk is far worse** (−0.41 nats). A frozen model has never read that way.
- **Re-running layers 14–17 in place of 12–15 makes every-chunk napping help, with no training.** On 400 fresh
  items, with the claim committed beforehand: +0.124 nats [+0.087, +0.161] and +3.5 accuracy points [+1.0, +6.0].
  It beats a random edit of the same size (by 0.195), a length-only edit (by 0.103) and a rescale (by 0.141).
  Layers 16–19 also hold on three sets of items (+0.053, +0.043, +0.067).
- **It carries over to a second fact template, at about a third of the size.** Different wording, 20 different
  answer words, 400 development items: +0.047 nats [+0.011, +0.084] and +4.0 accuracy points [+1.2, +6.8], again
  beating all three size-matched controls.
- **Most of the explanation does not carry over.** On the second template the original layers 12–15 design also
  helps, keys alone do not carry the gain, and a nap on a single chunk does no better than a length-only edit.
  Only "layers 14–17 on every chunk beats the untouched model and its controls" holds on both.
- **Next:** a held-out run on both templates, 1,000 fresh items each. Its plan is frozen in
  [DESIGN.md](DESIGN.md), "Rung 1b".

## How we will know

Not by a benchmark score going up. A score can move for reasons that have nothing to do with memory, which is what [loop-lab](https://github.com/Heman10x-NGU/loop-lab) found for a related trick.

The test is direct:

- Hide a made-up fact early in a long text.
- Add unrelated text after it.
- Ask for the fact.
- Compare four versions on the same items: no rewrite; rewrite the notes for the passage containing the fact; rewrite the notes for an unrelated passage; scramble the notes by the same amount at random.

If only the second version helps, the model is using its tidied notes. If the others help just as much, it is not.

## What it will and will not do

| | Expected |
|---|---|
| Short questions (a few dozen tokens) | No change. The text ends before the first re-read, and the model is otherwise untouched. |
| Long documents, many examples in the prompt, facts needed much later | This is where an effect could appear. |
| Permanent learning | None. The notes live in the context and disappear with it. |
| With no training at all | Probably nothing. Stated in advance. |
| With a few tens of thousands of trained gate values | Open question. This is the experiment. |

## Plan

| Step | What | Trained parameters |
|---|---|---:|
| 0 | Build it and prove the untouched model is bit-identical | 0 |
| 1 | Planted-fact test with no training | 0 |
| 2 | Train only the gates that decide how much of the rewrite to keep | about 92,000 |
| 3 | Add a small adapter that is active only while re-reading | 328,000–655,000 |
| 4 | Ideas from the biology of sleep: re-read selectively, cap the size of edits, interleave old and new | |

Pass/fail thresholds, sample sizes and controls are fixed in [DESIGN.md](DESIGN.md) before anything is run.

## Model and hardware

Qwen3-0.6B-Base. Development started on a single 6 GB GTX 1660 Ti; experiment runs are now on a free-tier Colab T4 in half precision, checked against full precision. The same model and harness as loop-lab, where a per-layer probe already shows which layers tolerate being re-run.

## Sources

- Lee et al., *Sample-Efficient In-Context Adaptation via Sleep*, [arXiv 2611.32802](https://arxiv.org/abs/2611.32802)
- Lee, McLeish, Goldstein, Fanti, *Language Models Need Sleep*, [arXiv 2605.26099](https://arxiv.org/abs/2605.26099)
- Oomerjee, Fountas, Bou Ammar, Wang, *Bottlenecked Transformers: Periodic KV Cache Consolidation for Generalised Reasoning*, ICLR 2026
- Chen et al., *Training-Free Looped Transformers*, [arXiv 2605.23872](https://arxiv.org/abs/2605.23872)
- Girardeau et al. 2009 (ripple suppression impairs spatial memory); Rudoy et al. 2009 (targeted memory reactivation); Maingret et al. 2016 (hippocampo-cortical coupling); de Vivo et al. 2017 (synaptic scaling across sleep); Boyce et al. 2016 (REM theta and memory); Donlea et al. 2011 (sleep induction and memory in flies)

The biology is a source of hypotheses here, not evidence that any of this works in a transformer.

## Review

The first draft of the design was reviewed adversarially by a second model before publication. It found three critical errors, including a wrong novelty claim and a control that could not work. The changes are listed at the end of [DESIGN.md](DESIGN.md).
