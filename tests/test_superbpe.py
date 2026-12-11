"""SuperBPE and Super Combinatorial BPE (cbpe/superbpe.py, native/super_bpe): lossless round trips,
exact vocabulary budgets, cross-word cores, stored spellings and the five variations."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from test_roundtrip import HARD, TRAIN  # noqa: E402

from cbpe import load  # noqa: E402
from cbpe.superbpe import apply_super_variation, choose_spelling, gap_ok, split_gap  # noqa: E402

BIN = os.path.join(ROOT, "native", "super_bpe", "target", "release", "super_bpe")
needs_bin = pytest.mark.skipif(not os.path.exists(BIN), reason="cargo build --release in native/super_bpe")

TEXT = TRAIN + ("The United States of America is in North America. the United States, the united states. "
                "THE UNITED STATES OF AMERICA. iPhone and iPhone users; an IPHONE. Of The People. "
                "Note: the answer is one of the most important things. Q: the question. walking the dog, "
                "talking the talk. 3D printing in the 19th century used 10mg of 1,000 things in 2019. " * 40)
RULED = ("cap4", "colon", "whole")
SIZES = [520, 600]


@pytest.fixture(scope="module")
def toks(tmp_path_factory):
    import fineweb_vocab as fv
    d = tmp_path_factory.mktemp("fw")
    fv.DATA, fv.MIN_CHAR_FREQ = str(d), 5
    os.makedirs(d / "counts")
    (d / "train.txt").write_text(TEXT, encoding="utf-8")
    for mode in ("bpe", "cbpe"):
        subprocess.run([BIN, "count", mode, str(d / "train.txt"), fv.cnt("t", mode)], check=True)
    fv.train_superbpe("t", SIZES, 0.8)
    fv.train_cbpe("t", SIZES)
    fv.train_supercbpe("t", SIZES, 0.8)
    fv.train_supercbpe("t", SIZES, 1.0)
    fv.train_superbpe("t", SIZES, 0.8, RULED)
    fv.train_supercbpe("t", SIZES, 0.8, RULED)
    for mode in ("bpe", "cbpe"):
        subprocess.run([BIN, "count", mode, str(d / "train.txt"), fv.cnt("t", mode, ("digits",))], check=True,
                       env={**os.environ, "SUPER_RULES": "digits"})
    fv.train_superbpe("t", SIZES, 0.8, ("digits",))
    fv.train_supercbpe("t", SIZES, 0.8, ("digits",))
    out = {}
    for V in SIZES:
        for name in ("superbpe_f0.8", "cbpe", "supercbpe_f0.8", "supercbpe_f1.0", "superbpe_f0.8_cap4-colon-whole",
                     "supercbpe_f0.8_cap4-colon-whole", "superbpe_f0.8_digits", "supercbpe_f0.8_digits"):
            out[name, V] = load(os.path.join(fv.tokdir("t"), f"{name}_{V}.json"))
    return out


@needs_bin
@pytest.mark.parametrize("s", HARD + TEXT.splitlines()[:12] + [
    "the United States", "The united States", "tHE uNITED", "iPhone IPhone iphone", "a , b", "x  y", "x - y",
    "end. The start", "Of The People", "don’t won't", "e-mail", "(the) [of]"])
def test_roundtrip(toks, s):
    for k, t in toks.items():
        assert t.decode(t.encode(s)) == s, (k, s)


@needs_bin
def test_budget(toks):
    for (name, V), t in toks.items():
        assert t.vocab_size <= V - 1, (name, V, getattr(t, "sizes", None))  # tiny corpus: merges may run out
        if name.startswith("superbpe"):
            assert t.vocab_size == V - 1


@needs_bin
def test_cross_word_cores(toks):
    t = toks["supercbpe_f0.8", 600]
    assert any(" " in str(t.vocab[i]) for i in range(len(t.vocab)))
    sb = toks["superbpe_f0.8", 600]
    assert any(isinstance(v, str) and v.strip().count(" ") >= 1 for v in sb.vocab)
    # fewer tokens than restricted on the phrase-heavy text
    c = toks["cbpe", 600]
    s = "The United States of America is in North America. the United States, the united states."
    assert len(t.encode(s)) < len(c.encode(s))


def test_variations_and_spelling():
    assert apply_super_variation(1, "the United States") == "The United States"
    assert apply_super_variation(4, "the united states") == "The United States"
    assert apply_super_variation(4, "don't") == "Don't"
    assert apply_super_variation(2, "iPhone") == "IPHONE"
    assert apply_super_variation(1, "In the") == "In the"
    assert choose_spelling("in the", 100, 40, [("In the", 35), ("in The", 5)]) == "in the"
    assert apply_super_variation(3, "iPhone") == "iphone"
    s = choose_spelling("iphone", 100, 90, [("iPhone", 80), ("IPHONE", 10)])
    assert s == "iPhone"
    s = choose_spelling("the united states", 100, 70, [("the United States", 40), ("The United States", 30)])
    assert s == "the United States"


def test_gaps():
    for g in [" ", ",", ", ", " (", " - ", "'", "-", ". "]:
        assert gap_ok(g), g
    for g in ["", "  ", ",,", "\n", " ,, ", "a"]:
        assert not gap_ok(g), g
    assert split_gap(", ") == (",", " ")
    assert split_gap(" (") == ("", " (")
    assert split_gap("'") == ("'", "")


def _cross_tokens(t, text):
    """(token string, starts mid-word, ends mid-word) for every token spanning 2+ words"""
    import regex
    out, pos = [], 0
    for i in t.encode(text):
        tok = t.decode([i])
        a, b = pos, pos + len(tok)
        pos = b
        if regex.search(r"\p{L}[\s\p{P}]+\p{L}", tok.strip()):
            out.append((tok, a > 0 and text[a - 1].isalpha() and text[a].isalpha(),
                        b < len(text) and text[b - 1].isalpha() and text[b].isalpha()))
    assert pos == len(text)
    return out


@needs_bin
def test_rules(toks):
    """cap4: at most 4 words per token; colon: no ': '; whole: cross-word tokens are complete words"""
    for name in ("superbpe_f0.8_cap4-colon-whole", "supercbpe_f0.8_cap4-colon-whole"):
        t = toks[name, 600]
        strs = [t.stored(i) for i in range(len(t.vocab))] if hasattr(t, "stored") else t.vocab
        for v in strs:
            if isinstance(v, str):
                assert ": " not in v, (name, v)
                assert len([w for w in v.split() if any(c.isalnum() for c in w)]) <= 4, (name, v)
        cross = _cross_tokens(t, TEXT)
        assert cross, name
        bad = [c for c in cross if c[1] or c[2]]
        assert not bad, (name, bad[:5])


@needs_bin
def test_digits_join(toks):
    """rule digits: numbers may join cross-word tokens ("3d printing", "19th century")"""
    for name in ("superbpe_f0.8_digits", "supercbpe_f0.8_digits"):
        t = toks[name, 600]
        strs = [t.stored(i) for i in range(len(t.vocab))] if hasattr(t, "stored") else t.vocab
        assert any(isinstance(v, str) and any(c.isdigit() for c in v) and any(c.isalpha() for c in v)
                   for v in strs), name
        plain = toks[name.replace("_digits", ""), 600]
        s = "3D printing in the 19th century used 10mg of 1,000 things in 2019."
        assert len(t.encode(s)) < len(plain.encode(s)), name
