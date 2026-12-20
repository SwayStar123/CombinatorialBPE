"""SuperBPE-style tokenizers: a second training stage whose merges may cross word boundaries.

* SuperBPE (standard BPE, Liu et al. 2025): stage 1 is ordinary BPE over GPT-2 pretokens up to a
  transition vocabulary size t; stage 2 learns the remaining merges over *chunks*, maximal runs of
  pretokens that are words or single punctuation chars (SuperBPE's stage-2 pretokenizer: digits,
  runs of 2+ punctuation chars, newlines and runs of spaces still split). So " of the" or ", and"
  can become single tokens.

* Super Combinatorial BPE: the same two stages for the *core* of a Combinatorial BPE token only.
  Prefixes and suffixes stay the restricted symbol affixes (whitespace / punctuation). Stage 2 runs
  over *phrases*, runs of letter words joined by a gap of a single space or a single punctuation
  char (` ?P? ?` but not two spaces: " ", ", ", "-", " (", ...); a cross-word merge creates a core like "of the",
  "united states" or ", and the". A gap that is not merged away splits back into the left token's
  suffix and the right token's prefix, exactly as in the restricted tokenizer. Cores are trained
  case-folded but each core stores a spelling (its most useful written form: "iPhone",
  "the United States"), and five variations write it: as stored, Capitalised (first cased char
  upper), UPPER, lower, Title (the first cased char of every whitespace-separated word upper, the
  rest lower). A piece no variation writes is split into the two parts its merge joined, down to
  single characters, so encoding is lossless for any input (UTF-8 byte fallback).

Encoding is: stage-1 BPE per word (cbpe.bpe.CharBPE.split), then the stage-2 merges in rank order
over the chunk / phrase, all occurrences of the lowest-rank pair left to right; this is exactly the
state native/super_bpe reaches while training.
"""
from __future__ import annotations

import json

import regex

from .bpe import N_BYTES, CharBPE
from .tokenizers import GPT2_PAT, fold_char, longest_prefix_in, longest_suffix_in, unit_parts

JOINABLE = regex.compile(r"^(?: ?(?:[\p{L}\p{M}]+|[^\s\p{L}\p{M}\p{N}])|'(?:s|t|re|ve|m|ll|d))$")
# rule "digits": number pretokens join chunks too
JOINABLE_DIGITS = regex.compile(r"^(?: ?(?:[\p{L}\p{M}]+|\p{N}+|[^\s\p{L}\p{M}\p{N}])|'(?:s|t|re|ve|m|ll|d))$")
PUNCT = regex.compile(r"^[^\s\p{L}\p{M}\p{N}]$")


def gap_ok(g: str) -> bool:
    """` ?P? ?`, non-empty, not two spaces (native/super_bpe gap_ok)"""
    if not g or len(g) > 3:
        return False
    i, n = 0, len(g)
    if g[i] == " ":
        i += 1
    if i < n and g[i] != " ":
        if not PUNCT.match(g[i]):
            return False
        i += 1
    if i < n and g[i] == " " and i > 0 and g[i - 1] != " ":
        i += 1
    return i == n


def split_gap(g: str) -> tuple[str, str]:
    """A gap is the left word's suffix (non-space punctuation) + the right word's prefix."""
    i = 0
    while i < len(g) and not g[i].isspace() and PUNCT.match(g[i]):
        i += 1
    return g[:i], g[i:]


START, END = 1, 2  # flags: this symbol starts / ends at a word (pretoken / unit) boundary
# stage-2 rules (native/super_bpe, SUPER_RULES): "digits" lets numbers join phrases (counting and
# encoding); "whole" lets a cross-word merge join only complete words (training and encoding)
RULES = ("whole", "digits")
DEFAULT_RULES = ("digits",)


def word_flags(n: int) -> list:
    return [(START if k == 0 else 0) | (END if k == n - 1 else 0) for k in range(n)]


def apply_stage2(syms: list, ranks2: dict, whole: bool = False) -> list:
    """syms: [key, raw, gap, flags] (gap: None inside a word, else the gap string before this
    symbol; flags: START / END); ranks2: {(a, gap, b): (rank, result key)}. Merges the lowest-rank
    pair, all occurrences left to right, until none applies. whole: a cross-word pair is only
    merged where both sides are complete words (training rule "whole")."""
    def ok(i):
        return not whole or syms[i][2] is None or (syms[i - 1][3] & START and syms[i][3] & END)

    while len(syms) > 1:
        best, br = None, None
        for i in range(1, len(syms)):
            r = ranks2.get((syms[i - 1][0], syms[i][2], syms[i][0]))
            if r is not None and not ok(i):
                continue
            if r is not None and (br is None or r[0] < br):
                br, best = r[0], (syms[i - 1][0], syms[i][2], syms[i][0], r[1])
        if best is None:
            break
        a, g, b, res = best
        out, i = [], 0
        while i < len(syms):
            if i + 1 < len(syms) and syms[i][0] == a and syms[i + 1][2] == g and syms[i + 1][0] == b and ok(i + 1):
                out.append([res, syms[i][1] + (g or "") + syms[i + 1][1], syms[i][2],
                            (syms[i][3] & START) | (syms[i + 1][3] & END)])
                i += 2
            else:
                out.append(syms[i])
                i += 1
        syms = out
    return syms


def _ranks2(merges2, n_before):
    """[(a, gap, b, count)] -> {(a, gap, b): (rank, a + gap + b)}"""
    r = {}
    for k, (a, g, b, _) in enumerate(merges2):
        r.setdefault((a, g, b), (n_before + k, a + (g or "") + b))
    return r


# =================================================================================== SuperBPE
class SuperBPE:
    """Vocabulary: [256 bytes] + alphabet + stage-1 merges + stage-2 merges (+ EOS, not stored)."""

    def __init__(self, stage1: CharBPE, merges2: list, transition: int, rules=DEFAULT_RULES):
        self.rules = tuple(rules)
        self.whole = "whole" in self.rules
        self.joinable = JOINABLE_DIGITS if "digits" in self.rules else JOINABLE
        self.stage1 = stage1
        self.merges2 = [(a, None if g is None else g, b, c) for a, g, b, c in merges2]
        self.transition = transition
        self.vocab = list(stage1.vocab) + [a + (g or "") + b for a, g, b, _ in self.merges2]
        self.tok2id = {}
        for i, t in enumerate(self.vocab):
            if isinstance(t, str):
                self.tok2id.setdefault(t, i)
        self.ranks2 = _ranks2(self.merges2, len(stage1.merges))
        self._cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def chunks(self, text):
        cur, prev_j = [], False
        for w in GPT2_PAT.findall(text):
            j = bool(self.joinable.match(w))
            if not (j and prev_j and cur):
                if cur:
                    yield cur
                cur = []
            cur.append(w)
            prev_j = j
        if cur:
            yield cur

    def encode_chunk(self, ws):
        key = "\x00".join(ws)
        c = self._cache.get(key)
        if c is not None:
            return c
        syms = []
        for k, w in enumerate(ws):
            ps = self.stage1.split(w)
            for j, (p, fl) in enumerate(zip(ps, word_flags(len(ps)))):
                syms.append([p, p, "" if (k and not j) else None, fl])
        out = []
        for s, _, _, _ in apply_stage2(syms, self.ranks2, self.whole):
            i = self.tok2id.get(s)
            out.extend([i] if i is not None else list(s.encode("utf-8")))
        if len(self._cache) < 2_000_000:
            self._cache[key] = out
        return out

    def encode(self, text):
        return [i for ws in self.chunks(text) for i in self.encode_chunk(ws)]

    def decode(self, ids):
        return b"".join(t if isinstance(t, bytes) else t.encode("utf-8") for t in (self.vocab[i] for i in ids)
                        ).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "superbpe", "transition": self.transition, "rules": list(self.rules),
                       **self.stage1.to_dict(),
                       "merges2": self.merges2}, f, ensure_ascii=False)


# ======================================================================= Super Combinatorial BPE
VARIATIONS_SUPER = ["as stored", "Capitalised", "UPPER", "lower", "Title"]


def _cap(s):
    """the first cased char upper (unchanged if it already is), the rest as stored"""
    for i, ch in enumerate(s):
        if ch.upper() != ch.lower():
            return s[:i] + ch.upper() + s[i + 1:]
    return s


def _title(s):
    out, start = [], True
    for ch in s:
        if ch.isspace():
            start = True
            out.append(ch)
        elif ch.upper() != ch.lower():
            out.append(ch.upper() if start else ch.lower())
            start = False
        else:
            out.append(ch)
    return "".join(out)


def apply_super_variation(v: int, s: str) -> str:
    if v == 0:
        return s
    if v == 1:
        return _cap(s)
    if v == 2:
        return s.upper()
    if v == 3:
        return s.lower()
    return _title(s)


def choose_spelling(folded: str, total: int, other: int, spellings: list) -> str:
    """The stored spelling that lets the five variations write the most occurrences
    (ties: the folded form, then the most frequent spelling)."""
    obs = [(folded, total - other)] + [(r, c) for r, c in spellings]
    best, best_cov = folded, -1
    for cand, _ in sorted(obs, key=lambda x: (x[0] != folded, -x[1])):
        forms = {apply_super_variation(v, cand) for v in range(5)}
        cov = sum(c for r, c in obs if r in forms)
        if cov > best_cov:
            best, best_cov = cand, cov
    return best


class SuperCombinatorialBPE:
    """token = (variation, prefix, core, suffix). Core vocabulary: [256 bytes] + alphabet +
    stage-1 merges + stage-2 merges; `spelling[core id]` is the stored form (default: the core)."""

    N_VAR = 5

    def __init__(self, stage1: CharBPE, merges2: list, prefixes, suffixes, spelling: dict, transition: int,
                 rules=DEFAULT_RULES):
        self.rules = tuple(rules)
        self.whole = "whole" in self.rules
        self.digits = "digits" in self.rules
        assert prefixes[0] == "" and suffixes[0] == ""
        self.stage1 = stage1
        self.merges2 = [(a, g, b, c) for a, g, b, c in merges2]
        self.transition = transition
        self.prefixes, self.suffixes = list(prefixes), list(suffixes)
        self.p2id = {p: i for i, p in enumerate(self.prefixes) if p}
        self.s2id = {s: i for i, s in enumerate(self.suffixes) if s}
        self.max_p = max(map(len, self.prefixes))
        self.max_s = max(map(len, self.suffixes))
        self.vocab = list(stage1.vocab) + [a + (g or "") + b for a, g, b, _ in self.merges2]
        self.tok2id = {}
        for i, t in enumerate(self.vocab):
            if isinstance(t, str):
                self.tok2id.setdefault(t, i)
        self.spelling = {int(k): v for k, v in spelling.items()}
        self.ranks2 = _ranks2(self.merges2, len(stage1.merges))
        # how each core string was made: key -> (a, gap, b)
        self.parent = {}
        for a, b in stage1.merges:
            self.parent.setdefault(a + b, (a, None, b))
        for a, g, b, _ in self.merges2:
            self.parent.setdefault(a + (g or "") + b, (a, g, b))
        self._cache = {}

    @property
    def sizes(self):
        return {"variation": self.N_VAR, "prefix": len(self.prefixes), "core": len(self.vocab),
                "suffix": len(self.suffixes)}

    @property
    def vocab_size(self):
        return sum(self.sizes.values())

    def stored(self, cid):
        return self.spelling.get(cid, self.vocab[cid])

    # ------------------------------------------------------------------ encode
    def _word_syms(self, word, fold):
        """stage-1 pieces of a word: [folded key, raw]"""
        if fold:
            f = "".join(fold_char(ch, True, False)[0] for ch in word)
        else:
            f = word
        out, pos = [], 0
        ps = self.stage1.split(f)
        for p, fl in zip(ps, word_flags(len(ps))):
            out.append([p, word[pos:pos + len(p)], None, fl])
            pos += len(p)
        return out

    def _expand(self, sym, out):
        """append (variation, core id, raw, gap) tokens for a merged symbol, splitting it into its
        parents while no variation writes it"""
        key, raw, gap = sym[0], sym[1], sym[2]
        cid = self.tok2id.get(key)
        if cid is None:  # a char outside the alphabet
            bs = raw.encode("utf-8")
            out.append((0, bs[0], raw, gap))
            out.extend((0, b, None, None) for b in bs[1:])
            return
        st = self.stored(cid)
        for v in range(self.N_VAR):
            if apply_super_variation(v, st) == raw:
                out.append((v, cid, raw, gap))
                return
        par = self.parent.get(key)
        if par is None:  # single char whose case no variation writes: bytes
            bs = raw.encode("utf-8")
            out.append((0, bs[0], raw, gap))
            out.extend((0, b, None, None) for b in bs[1:])
            return
        a, g, b = par
        self._expand([a, raw[:len(a)], gap], out)
        self._expand([b, raw[len(a) + len(g or ""):], g], out)

    def _plain(self, s):
        """core tokens for a string without case (digits, affix residues, junk)"""
        ps = self.stage1.split(s)
        syms = [[p, p, None, fl] for p, fl in zip(ps, word_flags(len(ps)))]
        out = []
        for sym in apply_stage2(syms, self.ranks2, self.whole):
            self._expand(sym, out)
        return [(v, 0, c, 0) for v, c, _, _ in out]

    def _encode_group(self, units):
        """units: [(pre, word, suf)] of one phrase (or a single digit word)"""
        key = units if len(units) > 1 else units[0]
        c = self._cache.get(key)
        if c is not None:
            return c
        syms = []
        for k, (pre, w, suf) in enumerate(units):
            ws = self._word_syms(w, not w[0].isnumeric())
            if k:
                ws[0][2] = units[k - 1][2] + pre
            syms.extend(ws)
        toks = []
        for sym in apply_stage2(syms, self.ranks2, self.whole):
            self._expand(sym, toks)
        # affixes: the phrase prefix / suffix, and each gap left between two tokens
        n = len(toks)
        pre_of = [""] * n
        suf_of = [""] * n
        pre_of[0] = units[0][0]
        suf_of[-1] = units[-1][2]
        for j in range(1, n):
            g = toks[j][3]
            if g:
                sp, pp = split_gap(g)
                suf_of[j - 1] += sp
                pre_of[j] = pp
        out = []
        for j, (v, cid, _, _) in enumerate(toks):
            p, pre_rest = longest_suffix_in(pre_of[j], self.p2id, self.max_p) if pre_of[j] else (0, "")
            s, suf_rest = longest_prefix_in(suf_of[j], self.s2id, self.max_s) if suf_of[j] else (0, "")
            if pre_rest:
                out.extend(self._plain(pre_rest))
            out.append((v, p, cid, s))
            if suf_rest:
                out.extend(self._plain(suf_rest))
        if len(self._cache) < 2_000_000:
            self._cache[key] = out
        return out

    def groups(self, text):
        """phrases (runs of letter words joined by an allowed gap), single digit words, junk"""
        cur, prev_letter = [], False
        for pre, w, suf in unit_parts(text):
            if not w:
                if cur:
                    yield tuple(cur)
                    cur = []
                yield pre
                prev_letter = False
                continue
            letter = self.digits or not w[0].isnumeric()
            g = cur[-1][2] + pre if cur else None
            if letter and prev_letter and cur and (gap_ok(g) or (self.digits and g == "")):
                cur.append((pre, w, suf))
            else:
                if cur:
                    yield tuple(cur)
                cur = [(pre, w, suf)]
            prev_letter = letter
            if not letter:
                yield tuple(cur)
                cur = []
        if cur:
            yield tuple(cur)

    def encode(self, text):
        out = []
        for g in self.groups(text):
            if isinstance(g, str):
                out.extend(self._plain(g))
            else:
                out.extend(self._encode_group(g))
        return out

    # ------------------------------------------------------------------ decode
    def token_bytes(self, tok):
        v, p, c, s = tok
        t = self.vocab[c]
        core = t if isinstance(t, bytes) else apply_super_variation(v, self.stored(c)).encode("utf-8")
        return self.prefixes[p].encode("utf-8") + core + self.suffixes[s].encode("utf-8")

    def decode(self, toks):
        return b"".join(self.token_bytes(t) for t in toks).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "super_combinatorial", "transition": self.transition, "prefixes": self.prefixes,
                       "suffixes": self.suffixes, "spelling": self.spelling, "rules": list(self.rules),
                       "train_stats": getattr(self, "train_stats", None),
                       **self.stage1.to_dict(),
                       "merges2": self.merges2}, f, ensure_ascii=False)


def load_super(d):
    stage1 = CharBPE.from_dict(d)
    m2 = [tuple(m) for m in d["merges2"]]
    if d["type"] == "superbpe":
        return SuperBPE(stage1, m2, d["transition"], d.get("rules", ()))
    return SuperCombinatorialBPE(stage1, m2, d["prefixes"], d["suffixes"], d["spelling"], d["transition"],
                                 d.get("rules", ()))


assert N_BYTES == 256
