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
                "THE UNITED STATES OF AMERICA. iPhone and iPhone users; an IPHONE. Of The People. " * 40)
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
    out = {}
    for V in SIZES:
        for name in ("superbpe_f0.8", "cbpe", "supercbpe_f0.8", "supercbpe_f1.0"):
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
