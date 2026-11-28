# nap-lm

**Can a frozen language model improve its own notes by re-reading what it just read?**

Status: the wiring tests pass, the no-training test has development results, and its held-out run is frozen in [DESIGN.md](DESIGN.md). Results will be written up here whatever they show.

## The idea in plain words

1. **A language model takes notes as it reads.** For every word-piece, each of its layers stores a small pair of vectors. When the model later needs something from earlier in the text, it does not look at the earlier words. It looks at these notes.

2. **The notes are written once, in a hurry.** The note for word 50 is made the instant word 50 arrives, before the model has seen word 51. It is never touched again.

3. **People do not work like that.** After reading a page you can pause, think it over, and tidy your notes. Animals appear to do something like this during sleep: experiments that interrupt the brain's replay of recent experience damage later memory, and experiments that cue a specific memory during sleep improve that memory and not others.

4. **Two 2026 papers gave language models a version of this**, and called it sleep. After each chunk of text, the model takes extra passes over the chunk and uses them to rewrite its notes. Text that comes later is then predicted better. One paper reports the model needing 2.39× less context to reach the same quality.

5. **Both papers train a whole model to do it.** A third trains a separate add-on network for a frozen model.

6. **This project asks the cheapest version of the question.** Take an ordinary, already-trained small model. Change none of its weights. After each chunk, let it re-run a few of its own middle layers over the chunk and blend the result into its notes. Does it then remember that chunk better?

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

Qwen3-0.6B-Base on a single 6 GB GTX 1660 Ti. The same model and harness as loop-lab, where a per-layer probe already shows which layers tolerate being re-run.

## Sources

- Lee et al., *Sample-Efficient In-Context Adaptation via Sleep*, [arXiv 2611.32802](https://arxiv.org/abs/2611.32802)
- Lee, McLeish, Goldstein, Fanti, *Language Models Need Sleep*, [arXiv 2605.26099](https://arxiv.org/abs/2605.26099)
- Oomerjee, Fountas, Bou Ammar, Wang, *Bottlenecked Transformers: Periodic KV Cache Consolidation for Generalised Reasoning*, ICLR 2026
- Chen et al., *Training-Free Looped Transformers*, [arXiv 2605.23872](https://arxiv.org/abs/2605.23872)
- Girardeau et al. 2009 (ripple suppression impairs spatial memory); Rudoy et al. 2009 (targeted memory reactivation); Maingret et al. 2016 (hippocampo-cortical coupling); de Vivo et al. 2017 (synaptic scaling across sleep); Boyce et al. 2016 (REM theta and memory); Donlea et al. 2011 (sleep induction and memory in flies)

The biology is a source of hypotheses here, not evidence that any of this works in a transformer.

## Review

The first draft of the design was reviewed adversarially by a second model before publication. It found three critical errors, including a wrong novelty claim and a control that could not work. The changes are listed at the end of [DESIGN.md](DESIGN.md).
