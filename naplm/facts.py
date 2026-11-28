"""Planted-fact items for rung 1 (DESIGN.md, "Rung 1").

An item is a document of `n_windows` windows of exactly WINDOW tokens of WikiText prose, with `n_facts` made-up
facts, each inserted whole into a different window, followed by a question about one of them (the target):

    The code word for the {Name} archive is {word}.               (inside some window)
    ...
    \\nQuestion: What is the code word for the {Name} archive?\\nAnswer:      -> answer is the single token " {word}"

Everything is built at the token level and every random choice comes from a generator seeded by
(split, seed, index), so an item is reproducible from those three numbers and the config.

Filler text: the `validation` split for development items, `test` for held-out items. WikiText-103 and WikiText-2
share their validation and test text (they differ only in the training split), and only wikitext-2-raw-v1 is in the
local cache, so that is what is loaded.

Names: pronounceable words from syllables. Each name is assigned to the development or held-out set by a hash of
the name, so the two name sets are disjoint by construction. With confusable=True all names in an item share their
first syllable (e.g. Velmar, Velrin, Velto); with confusable=False their first syllables all differ.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

WINDOW = 256
SPLITS = {"validation": 0, "test": 1}
WORDS = ["lamp", "river", "apple", "chair", "horse", "stone", "candle", "mirror", "garden", "window",
         "bottle", "ribbon", "tiger", "pencil", "basket", "anchor", "rocket", "violin", "carpet", "feather"]
FACT = " The code word for the {name} archive is {word}."
QUESTION = "\nQuestion: What is the code word for the {name} archive?\nAnswer:"
# A second template with its own answer words, never used while choosing a method. It exists to check that a result
# found on template A is not tied to A's wording or to A's 20 words.
WORDS_B = ["hammer", "ladder", "blanket", "bucket", "helmet", "lantern", "whistle", "saddle", "needle", "shovel",
           "trumpet", "pillow", "kettle", "marble", "button", "compass", "banner", "sword", "jacket", "guitar"]
TEMPLATES = {
    "A": {"fact": FACT, "question": QUESTION, "words": WORDS, "name_ctx": " the {name} archive"},
    "B": {"fact": " {name} keeps a {word} in the locked room.",
          "question": "\nQuestion: What does {name} keep in the locked room?\nAnswer: a",
          "words": WORDS_B, "name_ctx": " {name}"},
}

_ONSETS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "gr", "kr", "pl", "tr"]
_VOWELS = ["a", "e", "i", "o", "u"]
_CODAS = ["", "", "n", "r", "l", "s", "m"]


def name_split(name: str) -> str:
    """Which item set may use this name. Disjoint by construction."""
    return "validation" if hashlib.sha1(name.encode()).digest()[0] % 2 == 0 else "test"


def _syllable(rng) -> str:
    return str(rng.choice(_ONSETS)) + str(rng.choice(_VOWELS)) + str(rng.choice(_CODAS))


def make_names(rng, n: int, split: str, confusable: bool) -> list[str]:
    names, firsts = [], set()
    shared = _syllable(rng)
    while len(names) < n:
        first = shared if confusable else _syllable(rng)
        if not confusable and first in firsts:
            continue
        rest = _syllable(rng) if rng.random() < 0.5 else _syllable(rng) + _syllable(rng)
        name = (first + rest).capitalize()
        if name in names or name_split(name) != split or not 5 <= len(name) <= 10:
            continue
        names.append(name)
        firsts.add(first)
    return names


# ----------------------------------------------------------------------------- filler

@lru_cache(maxsize=None)
def wikitext_ids(split: str) -> np.ndarray:
    """The whole WikiText split as one token stream (lines joined as in the raw files)."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return np.asarray(_tokenizer().encode("".join(ds["text"]), add_special_tokens=False), dtype=np.int64)


@lru_cache(maxsize=None)
def _word_start(split: str) -> np.ndarray:
    """True where a filler token begins with whitespace, i.e. where a sentence can be inserted between words."""
    tok, ids = _tokenizer(), wikitext_ids(split)
    uniq = np.unique(ids)
    is_start = {int(i): tok.decode([int(i)])[:1].isspace() for i in uniq}
    return np.array([is_start[int(i)] for i in ids])


@lru_cache(maxsize=None)
def _tokenizer():
    from transformers import AutoTokenizer

    from .core import MODEL, MODEL_REVISION
    return AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)


@lru_cache(maxsize=None)
def word_ids(template: str = "A") -> tuple[int, ...]:
    """Token id of ' {word}' for every candidate word; checks each is exactly one token."""
    tok = _tokenizer()
    out = []
    for w in TEMPLATES[template]["words"]:
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"' {w}' is {len(ids)} tokens")
        out.append(ids[0])
    if len(set(out)) != len(out):
        raise ValueError("candidate words share a token")
    return tuple(out)


# ----------------------------------------------------------------------------- items

@dataclass
class Item:
    item_id: str
    doc: list[int]                 # n_windows * WINDOW tokens
    question: list[int]
    answer: int                    # token id of ' {word}' for the target
    answer_index: int              # index of that word in WORDS
    target: int                    # index of the target fact
    target_window: int
    other_window: int              # fact-free window for the nap_other control
    fact_windows: list[int]        # window of fact i
    fact_spans: list[list[int]]    # [start, end) token positions of fact i in doc
    names: list[str]
    words: list[str]
    filler_offset: int
    delay: int = field(default=0)  # tokens from the end of the target fact to the end of the document
    window_delay: int = field(default=0)  # tokens from the end of the target's window to the end of the document
    template: str = field(default="A")

    def meta(self) -> dict:
        d = asdict(self)
        d.pop("doc")
        d.pop("question")
        return d


def make_item(split: str, seed: int, index: int, n_windows: int, n_facts: int, confusable: bool,
              template: str = "A") -> Item:
    """Template "A" is the default and is unchanged. Another template uses the same random streams, so for the same
    (split, seed, index) it shares layout and filler with A; use a different seed for an independent set."""
    T = TEMPLATES[template]
    WORDS, FACT, QUESTION = T["words"], T["fact"], T["question"]   # shadow the module-level template A
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    if n_facts > n_windows - 2:
        raise ValueError(f"{n_facts} facts in {n_windows} windows leaves fewer than two fact-free windows")
    tok = _tokenizer()
    rng = np.random.default_rng([SPLITS[split], seed, index, 0])
    # names from their own stream, so items that differ only in confusability share filler, layout and words
    names = make_names(np.random.default_rng([SPLITS[split], seed, index, 1]), n_facts, split, confusable)
    word_idx = rng.choice(len(WORDS), size=n_facts, replace=False)
    words = [WORDS[i] for i in word_idx]
    fact_windows = sorted(rng.choice(n_windows, size=n_facts, replace=False).tolist())
    rng.shuffle(fact_windows)          # fact i lives in fact_windows[i]; order of facts is random
    target = int(rng.integers(n_facts))

    stream, starts = wikitext_ids(split), _word_start(split)
    offset = int(rng.integers(0, len(stream) - n_windows * WINDOW - 1))
    pos = offset
    doc, spans = [], [None] * n_facts
    for w in range(n_windows):
        if w in fact_windows:
            i = fact_windows.index(w)
            fact = tok.encode(FACT.format(name=names[i], word=words[i]), add_special_tokens=False)
            k = WINDOW - len(fact)
            # insert between words: the filler token that follows the fact must begin with whitespace
            ok = [p for p in range(k + 1) if starts[pos + p]]
            p = int(rng.choice(ok))
            spans[i] = [len(doc) + p, len(doc) + p + len(fact)]
            doc += stream[pos : pos + p].tolist() + fact + stream[pos + p : pos + k].tolist()
            pos += k
        else:
            doc += stream[pos : pos + WINDOW].tolist()
            pos += WINDOW
        assert len(doc) == (w + 1) * WINDOW

    free = [w for w in range(n_windows) if w not in fact_windows]
    tw = fact_windows[target]
    after = [w for w in free if w > tw]
    before = [w for w in free if w < tw]
    other = after[0] if after else before[-1]   # directly after the target's window when possible

    question = tok.encode(QUESTION.format(name=names[target]), add_special_tokens=False)
    answer = word_ids(template)[word_idx[target]]
    # the name must tokenise identically in the fact and the question
    name_tok = tok.encode(T["name_ctx"].format(name=names[target]), add_special_tokens=False)
    fs, fe = spans[target]
    if not (_contains(doc[fs:fe], name_tok) and _contains(question, name_tok)):
        raise RuntimeError(f"name {names[target]!r} tokenises differently in fact and question")
    if doc[fs:fe].count(answer) != 1:
        raise RuntimeError("answer token not found once in its fact")
    return Item(f"{split}-{seed}-{index}" + ("" if template == "A" else f"-{template}"), doc, question, int(answer),
                int(word_idx[target]), target, tw, other, fact_windows, spans, names, words, offset,
                delay=len(doc) - fe, window_delay=len(doc) - (tw + 1) * WINDOW, template=template)


def _contains(seq, sub) -> bool:
    return any(seq[i : i + len(sub)] == sub for i in range(len(seq) - len(sub) + 1))
