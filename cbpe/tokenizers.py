"""Standard BPE baselines and the Combinatorial BPE tokenizer.

Combinatorial token = (variation, prefix, core, suffix)

* variation: hand-coded case transform applied to the core: 0 = as-is, 1 = Capitalised,
  2 = ALL CAPS.  This is the only language-specific-ish knowledge, and it is driven by
  Unicode case mappings, so it works for any cased script (Latin, Cyrillic, Greek, ...)
  and is simply unused for uncased ones (Devanagari, CJK, ...).
* prefix: a learned string of non-letter characters glued to the left of the word
  (" ", "\n\n", " (", ' "', " «", ...).
* core: a learned BPE piece over case-normalised text.
* suffix: a learned string of non-letter, non-space characters glued to the right
  (",", ".", "),", '."', "?", ...).

A word that needs several core pieces becomes several tokens; the prefix rides on the
first one and the suffix on the last one. Everything is lossless (byte fallback).

The vocabulary budget is shared: N = |variations| + |prefixes| + |suffixes| + |core|,
i.e. the same number of embedding rows as a standard BPE with vocab N. How the budget
is split between affixes and core merges is learned: an affix is kept only if it saves
more tokens on the training data than the core merge it displaces.
"""
from __future__ import annotations

import json
import os
from collections import Counter

import regex

from .bpe import N_BYTES, CharBPE

# --------------------------------------------------------------------- patterns
# Letters include combining marks (\p{M}) so Indic scripts are not shredded; applied
# identically to all tokenizers for fairness.
GPT2_PAT = regex.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+""")
CL100K_PAT = regex.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,3}"""
    r"""| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")
# unit = <non-alnum run> <letters | digits> <non-space non-alnum run>   |   trailing junk
COMB_PAT = regex.compile(
    r"([^\p{L}\p{M}\p{N}]*)([\p{L}\p{M}]+|\p{N}+)([^\s\p{L}\p{M}\p{N}]*)|([^\p{L}\p{M}\p{N}]+)")
# optional split of identifiers at case changes: getUserName -> get|User|Name, HTTPServer -> HTTP|Server
CAMEL_SPLIT = regex.compile(r"(?<=\p{Ll})(?=\p{Lu})|(?<=\p{Lu})(?=\p{Lu}\p{Ll})")
# variant: trailing punctuation attaches to the *next* word's prefix (", which") -> no suffixes
COMB_PAT_LEFT = regex.compile(r"([^\p{L}\p{M}\p{N}]*)([\p{L}\p{M}]+|\p{N}+)()|([^\p{L}\p{M}\p{N}]+)")


class StandardBPE:
    """Regex pretokenisation + char-level BPE with byte fallback (GPT-2 / cl100k style)."""

    def __init__(self, bpe: CharBPE, pattern: str = "gpt2"):
        self.bpe = bpe
        self.pattern = pattern
        self.pat = {"gpt2": GPT2_PAT, "cl100k": CL100K_PAT}[pattern]

    @property
    def vocab_size(self):
        return len(self.bpe)

    @staticmethod
    def train(text: str, vocab_size: int, pattern="gpt2", min_char_freq=20, verbose=False):
        pat = {"gpt2": GPT2_PAT, "cl100k": CL100K_PAT}[pattern]
        counts = Counter(m.group() for m in pat.finditer(text))
        return StandardBPE(CharBPE.train(counts, vocab_size, min_char_freq, verbose), pattern)

    def encode(self, text: str) -> list[int]:
        enc = self.bpe.encode
        return [i for w in self.pat.findall(text) for i in enc(w)]

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.bpe.id_bytes(i) for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "standard", "pattern": self.pattern, **self.bpe.to_dict()}, f)


# ------------------------------------------------------------------ case logic
VARIATIONS = ["as-is", "Capitalised", "UPPER", "Traditional"]
V_NONE, V_CAP, V_UPPER, V_TRAD = 0, 1, 2, 3
F_UP, F_TRAD = 1, 2  # per-character fold flags

# Chinese script variation (optional): cores are stored in Simplified; a Traditional char is
# folded only when converting its Simplified form back gives exactly that char (OpenCC tables,
# built by scripts/build_han_tables.py), so the fold is exactly invertible. CBPE_HAN_TABLE picks
# another table, e.g. han_st_data.json (the Traditional form most used in the training data).
_HAN_TABLE = os.environ.get("CBPE_HAN_TABLE", "han_st.json")
with open(os.path.join(os.path.dirname(__file__), "data", _HAN_TABLE), encoding="utf-8") as _f:
    _han = json.load(_f)
HAN_TO_TRAD: dict[str, str] = _han["to_trad"]
HAN_FOLD: dict[str, str] = _han["fold"]


def normalise_char(c: str) -> tuple[str, bool]:
    """-> (normalised char, was_upper). Only folds when the fold round-trips exactly."""
    lo = c.lower()
    if lo != c and len(lo) == 1 and lo.upper() == c:
        return lo, True
    return c, False


def fold_char(c: str, fold_case: bool, fold_han: bool) -> tuple[str, int]:
    """-> (normalised char, flag in {0, F_UP, F_TRAD})."""
    if fold_case:
        lo, up = normalise_char(c)
        if up:
            return lo, F_UP
    if fold_han:
        s = HAN_FOLD.get(c)
        if s is not None:
            return s, F_TRAD
    return c, 0


def piece_variation(piece: str, flags: list[int]):
    """Variation that turns the normalised piece back into the original, or None if the
    piece needs per-character treatment."""
    if not any(flags):
        return V_NONE
    if all(f != F_TRAD for f in flags):
        up = [f == F_UP for f in flags]
        if up[0] and not any(up[1:]):
            return V_CAP
        if all(up):
            return V_UPPER
        return None
    if all(f != F_UP for f in flags):
        # every convertible char must have been Traditional, else decoding would convert it too
        if all(f == F_TRAD for c, f in zip(piece, flags) if c in HAN_TO_TRAD):
            return V_TRAD
    return None


def apply_variation(v: int, s: str) -> str:
    if v == V_CAP:
        return s[0].upper() + s[1:]
    if v == V_UPPER:
        return s.upper()
    if v == V_TRAD:
        return "".join(HAN_TO_TRAD.get(c, c) for c in s)
    return s


def unit_parts(text: str, punct_to_next: bool = False):
    """Yield (pre, word, suf) for every unit; pure-junk units come back as (junk, '', '')."""
    for m in (COMB_PAT_LEFT if punct_to_next else COMB_PAT).finditer(text):
        if m.group(4) is not None:
            yield m.group(4), "", ""
        else:
            yield m.group(1), m.group(2), m.group(3)


def longest_suffix_in(s: str, table: dict[str, int], max_len: int) -> tuple[int, str]:
    """Longest suffix of s found in table -> (id, remaining head of s)."""
    for k in range(min(len(s), max_len), 0, -1):
        i = table.get(s[-k:])
        if i is not None:
            return i, s[:-k]
    return 0, s


def longest_prefix_in(s: str, table: dict[str, int], max_len: int) -> tuple[int, str]:
    for k in range(min(len(s), max_len), 0, -1):
        i = table.get(s[:k])
        if i is not None:
            return i, s[k:]
    return 0, s


def n_variations(fold_case: bool, fold_han: bool) -> int:
    """Rows in the variation table (ids are fixed, so Traditional always sits at index 3)."""
    return 4 if fold_han else (3 if fold_case else 1)


class CombinatorialBPE:
    def __init__(self, core: CharBPE, prefixes: list[str], suffixes: list[str], fold_case: bool = True,
                 punct_to_next: bool = False, fold_han: bool = False, split_camel: bool = False,
                 letter_prefixes=(), letter_suffixes=()):
        """letter_prefixes / letter_suffixes: optional closed-class morphemes (e.g. re-, un-, -s, -ing,
        mined by experiments/mine_affixes.py) that may be split off a word into its prefix / suffix,
        joined with the surrounding punctuation affix, when the rest of the word is a single core."""
        assert prefixes[0] == "" and suffixes[0] == ""
        self.letter_prefixes = sorted(letter_prefixes, key=len, reverse=True)
        self.letter_suffixes = sorted(letter_suffixes, key=len, reverse=True)
        self.core = core
        self.fold_case = fold_case
        self.fold_han = fold_han
        self.split_camel = split_camel
        self.punct_to_next = punct_to_next
        self.prefixes = list(prefixes)
        self.suffixes = list(suffixes)
        self.p2id = {p: i for i, p in enumerate(self.prefixes) if p}
        self.s2id = {s: i for i, s in enumerate(self.suffixes) if s}
        self.max_p = max(map(len, self.prefixes))
        self.max_s = max(map(len, self.suffixes))
        self._cache: dict[tuple[str, str, str], list[tuple[int, int, int, int]]] = {}

    @property
    def sizes(self):
        return {"variation": n_variations(self.fold_case, self.fold_han), "prefix": len(self.prefixes),
                "core": len(self.core), "suffix": len(self.suffixes)}

    @property
    def vocab_size(self):
        """Embedding rows needed (sum of factor tables) -> comparable to standard vocab size."""
        return sum(self.sizes.values())

    # --------------------------------------------------------------- encode
    def _encode_word(self, word: str, stats: Counter | None = None) -> list[tuple[int, int]]:
        """-> list of (variation, core_id). `stats` (optional) counts chars that needed the
        per-character fallback ("fallback_chars") out of all chars ("chars")."""
        if self.split_camel:
            return [t for part in CAMEL_SPLIT.split(word) for t in self._encode_segment(part, stats)]
        return self._encode_segment(word, stats)

    def _encode_segment(self, word: str, stats: Counter | None = None) -> list[tuple[int, int]]:
        if stats is not None:
            stats["chars"] += len(word)
        if not (self.fold_case or self.fold_han):
            return [(V_NONE, c) for c in self.core.encode(word)]
        norm, flags = [], []
        for ch in word:
            n, fl = fold_char(ch, self.fold_case, self.fold_han)
            norm.append(n)
            flags.append(fl)
        core = self.core
        out, pos = [], 0
        for piece in core.split("".join(norm)):
            n = len(piece)
            f = flags[pos:pos + n]
            orig = word[pos:pos + n]
            pos += n
            cid = core.tok2id.get(piece)
            if cid is None:  # char outside alphabet -> raw UTF-8 bytes of the original char
                out.extend((V_NONE, b) for b in orig.encode("utf-8"))
                continue
            v = piece_variation(piece, f)
            if v is not None:
                out.append((v, cid))
            else:  # mixed case / script inside one piece (e.g. "cDo"): per character
                if stats is not None:
                    stats["fallback_chars"] += n
                for ch, o, fl in zip(piece, orig, f):
                    ci = core.tok2id.get(ch)
                    if ci is None:
                        out.extend((V_NONE, b) for b in o.encode("utf-8"))
                    else:
                        out.append(({F_UP: V_CAP, F_TRAD: V_TRAD}.get(fl, V_NONE), ci))
        return out

    @staticmethod
    def split_letter_affixes(pre, word, suf, lps, lss, is_core):
        """All ways to move a letter prefix / suffix from `word` into the unit's prefix / suffix,
        longest affixes first, keeping only those whose remaining stem satisfies is_core."""
        out = []
        for ap in list(lps) + [""]:
            if ap and not word.startswith(ap):
                continue
            for as_ in list(lss) + [""]:
                if not (ap or as_) or (as_ and not word.endswith(as_)):
                    continue
                stem = word[len(ap):len(word) - len(as_)]
                if len(stem) >= 2 and is_core(stem):
                    out.append((pre + ap, stem, as_ + suf, len(ap), len(as_)))
        return out

    def _decompose(self, pre, word, suf):
        """(pre, stem, suf) with a letter affix moved out of the word, if the word is not a single
        core, the stem is, and the combined affixes exist; else None."""
        if not (self.letter_prefixes or self.letter_suffixes) or len(self._encode_word(word)) == 1:
            return None
        one_core = lambda st: len(self._encode_word(st)) == 1  # noqa: E731
        for pre2, stem, suf2, lp, ls in self.split_letter_affixes(pre, word, suf, self.letter_prefixes,
                                                                     self.letter_suffixes, one_core):
            p, _ = longest_suffix_in(pre2, self.p2id, self.max_p)
            s, _ = longest_prefix_in(suf2, self.s2id, self.max_s)
            if (not lp or (p and len(self.prefixes[p]) >= lp)) and (not ls or (s and len(self.suffixes[s]) >= ls)):
                return pre2, stem, suf2
        return None

    def encode_unit(self, pre: str, word: str, suf: str) -> list[tuple[int, int, int, int]]:
        key = (pre, word, suf)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        toks = []
        if word:
            dec = self._decompose(pre, word, suf)
            if dec is not None:
                pre, word, suf = dec
        if not word:  # junk run with no letters/digits (e.g. end of text)
            toks = [(V_NONE, 0, c, 0) for c in self.core.encode(pre)]
        else:
            p, pre_rest = longest_suffix_in(pre, self.p2id, self.max_p)
            s, suf_rest = longest_prefix_in(suf, self.s2id, self.max_s)
            toks.extend((V_NONE, 0, c, 0) for c in self.core.encode(pre_rest))
            body = [[v, 0, c, 0] for v, c in self._encode_word(word)]
            body[0][1] = p
            body[-1][3] = s
            toks.extend(map(tuple, body))
            toks.extend((V_NONE, 0, c, 0) for c in self.core.encode(suf_rest))
        if len(self._cache) < 3_000_000:
            self._cache[key] = toks
        return toks

    def encode(self, text: str) -> list[tuple[int, int, int, int]]:
        out = []
        for parts in unit_parts(text, self.punct_to_next):
            out.extend(self.encode_unit(*parts))
        return out

    # --------------------------------------------------------------- decode
    def token_bytes(self, tok) -> bytes:
        v, p, c, s = tok
        t = self.core.vocab[c]
        core = t if isinstance(t, bytes) else apply_variation(v, t).encode("utf-8")
        return self.prefixes[p].encode("utf-8") + core + self.suffixes[s].encode("utf-8")

    def token_str(self, tok) -> str:
        return self.token_bytes(tok).decode("utf-8", errors="replace")

    def decode(self, toks) -> str:
        return b"".join(self.token_bytes(t) for t in toks).decode("utf-8", errors="replace")

    # ---------------------------------------------------------------- train
    @staticmethod
    def _core_corpus(word_counts, pre_counts, suf_counts, junk_counts, p2id, s2id, fold_case=True,
                     fold_han=False):
        """String frequencies the core BPE must learn to encode, given an affix set."""
        max_p = max(map(len, p2id), default=0)
        max_s = max(map(len, s2id), default=0)
        corpus: Counter = Counter()
        for w, c in word_counts.items():
            corpus["".join(fold_char(ch, fold_case, fold_han)[0] for ch in w)] += c
        for pre, c in pre_counts.items():
            rest = longest_suffix_in(pre, p2id, max_p)[1]
            if rest:
                corpus[rest] += c
        for suf, c in suf_counts.items():
            rest = longest_prefix_in(suf, s2id, max_s)[1]
            if rest:
                corpus[rest] += c
        corpus.update(junk_counts)
        return corpus

    @staticmethod
    def train(text: str, vocab_size: int, min_char_freq=20, max_affix_candidates=None,
              min_affix_freq=10, max_affix_len=16, n_prefix=None, n_suffix=None,
              fold_case=True, punct_to_next=False, fold_han=False, split_camel=False,
              letter_prefixes=(), letter_suffixes=(), reference=None,
              verbose=False) -> "CombinatorialBPE":
        """If n_prefix / n_suffix are None the affix/core budget split is learned.
        fold_case=False / n_prefix=n_suffix=0 give the ablations (affixes only / case only).
        letter_prefixes / letter_suffixes (with `reference`, a trained CombinatorialBPE): words that are
        not a single core of `reference` but split into letter affix + a stem that is, are counted as
        that stem, with the letter affix joined to the unit's prefix / suffix."""
        lps = sorted(letter_prefixes, key=len, reverse=True)
        lss = sorted(letter_suffixes, key=len, reverse=True)
        counts = CombinatorialBPE.count_units(text, punct_to_next, split_camel, lps, lss, reference, fold_case,
                                              fold_han)
        return CombinatorialBPE.train_from_counts(*counts, vocab_size, min_char_freq, max_affix_candidates,
                                                  min_affix_freq, max_affix_len, n_prefix, n_suffix, fold_case,
                                                  punct_to_next, fold_han, split_camel, lps, lss, verbose)

    @staticmethod
    def count_units(text, punct_to_next=False, split_camel=False, lps=(), lss=(), reference=None, fold_case=True,
                    fold_han=False):
        """-> (word_counts, pre_counts, suf_counts, junk_counts) as train() uses them"""
        word_counts, pre_counts, suf_counts, junk_counts = Counter(), Counter(), Counter(), Counter()
        if lps or lss:
            fold = lambda w: "".join(fold_char(ch, fold_case, fold_han)[0] for ch in w)  # noqa: E731
            ref_cores = {v for v in reference.core.vocab if isinstance(v, str)}
            is_core = lambda st: fold(st) in ref_cores  # noqa: E731
            dec_cache = {}
        for pre, word, suf in unit_parts(text, punct_to_next):
            if word and (lps or lss) and not is_core(word):
                key = (pre, word, suf)
                if key not in dec_cache:
                    opts = CombinatorialBPE.split_letter_affixes(pre, word, suf, lps, lss, is_core)
                    dec_cache[key] = opts[0][:3] if opts else None
                if dec_cache[key] is not None:
                    pre, word, suf = dec_cache[key]
            if word:
                if split_camel:
                    word_counts.update(CAMEL_SPLIT.split(word))
                else:
                    word_counts[word] += 1
                pre_counts[pre] += 1
                suf_counts[suf] += 1
            else:
                junk_counts[pre] += 1

        return word_counts, pre_counts, suf_counts, junk_counts

    @staticmethod
    def candidates(counts, max_affix_len=16, min_affix_freq=10, max_affix_candidates=None):
        return [(a, c) for a, c in counts.most_common()
                if a and len(a) <= max_affix_len and c >= min_affix_freq][:max_affix_candidates]

    @staticmethod
    def learned_split(merge_counts, n_alphabet, p_cand, s_cand, budget):
        """Each core merge saves about its count in tokens, each affix about its frequency: keep the
        best of both. merge_counts: pass-1 core merges (any length >= the budget; BPE merge lists are
        prefix-closed, so one long pass 1 serves every smaller budget)."""
        n_free = budget - N_BYTES - n_alphabet
        gains = [(c, "m") for c in merge_counts[:n_free]]
        gains += [(c, "p") for _, c in p_cand] + [(c, "s") for _, c in s_cand]
        gains.sort(key=lambda g: -g[0])
        kept = Counter(kind for _, kind in gains[:n_free])
        return kept["p"], kept["s"], kept["m"]

    @staticmethod
    def train_from_counts(word_counts, pre_counts, suf_counts, junk_counts, vocab_size, min_char_freq=20,
                          max_affix_candidates=None, min_affix_freq=10, max_affix_len=16, n_prefix=None,
                          n_suffix=None, fold_case=True, punct_to_next=False, fold_han=False, split_camel=False,
                          lps=(), lss=(), verbose=False, pass1=None) -> "CombinatorialBPE":
        """train() from unit counts. pass1: optional (merge_counts, alphabet size) of a pass-1 core
        trained with at least this budget (see learned_split)."""
        p_cand = CombinatorialBPE.candidates(pre_counts, max_affix_len, min_affix_freq, max_affix_candidates)
        s_cand = CombinatorialBPE.candidates(suf_counts, max_affix_len, min_affix_freq, max_affix_candidates)
        n_var = n_variations(fold_case, fold_han)
        budget = vocab_size - n_var - 2  # 2 = the "no prefix"/"no suffix" rows

        if n_prefix is None or n_suffix is None:
            if pass1 is None:
                # pass 1: generous affix set, core trained to the full remaining budget
                p2id = {a: i + 1 for i, (a, _) in enumerate(p_cand)}
                s2id = {a: i + 1 for i, (a, _) in enumerate(s_cand)}
                corpus = CombinatorialBPE._core_corpus(word_counts, pre_counts, suf_counts, junk_counts, p2id,
                                                       s2id, fold_case, fold_han)
                if verbose:
                    print(f"  pass 1: {len(p_cand)} prefix / {len(s_cand)} suffix candidates", flush=True)
                core1 = CharBPE.train(corpus, budget, min_char_freq, verbose)
                pass1 = (core1.merge_counts, len(core1.alphabet))
            n_prefix, n_suffix, n_m = CombinatorialBPE.learned_split(pass1[0], pass1[1], p_cand, s_cand, budget)
            if verbose:
                print(f"  learned split: {n_prefix} prefixes, {n_suffix} suffixes, {n_m} core merges", flush=True)

        prefixes = [""] + [a for a, _ in p_cand[:n_prefix]]
        suffixes = [""] + [a for a, _ in s_cand[:n_suffix]]
        p2id = {a: i for i, a in enumerate(prefixes) if a}
        s2id = {a: i for i, a in enumerate(suffixes) if a}
        corpus = CombinatorialBPE._core_corpus(word_counts, pre_counts, suf_counts, junk_counts, p2id, s2id,
                                               fold_case, fold_han)
        core_size = vocab_size - n_var - len(prefixes) - len(suffixes)
        core = CharBPE.train(corpus, core_size, min_char_freq, verbose)
        tok = CombinatorialBPE(core, prefixes, suffixes, fold_case, punct_to_next, fold_han, split_camel,
                               lps, lss)
        tok.train_stats = CombinatorialBPE.split_stats(p_cand, s_cand, len(prefixes) - 1, len(suffixes) - 1,
                                                       pass1[0] if pass1 else None, core)
        return tok

    @staticmethod
    def split_stats(p_cand, s_cand, n_prefix, n_suffix, pass1_merge_counts, core):
        """what the affix / core split was based on, saved with the tokenizer: training frequency of
        every kept affix, how many candidates there were (the cap binds when all are kept), and the
        training count of the last core merge (the rarest core the budget bought)"""
        mc = getattr(core, "merge_counts", None) or []
        return {"prefix_train_counts": [c for _, c in p_cand[:n_prefix]],
                "suffix_train_counts": [c for _, c in s_cand[:n_suffix]],
                "prefix_candidates": len(p_cand), "suffix_candidates": len(s_cand),
                "affix_cap_binding": n_prefix == len(p_cand) or n_suffix == len(s_cand),
                "core_merges": len(mc), "last_core_merge_count": mc[-1] if mc else None,
                "pass1_merge_count_at_split": (pass1_merge_counts[len(mc) - 1]
                                               if pass1_merge_counts and 0 < len(mc) <= len(pass1_merge_counts)
                                               else None)}

    # ------------------------------------------------------------------- io
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "combinatorial", "prefixes": self.prefixes, "suffixes": self.suffixes,
                       "fold_case": self.fold_case, "punct_to_next": self.punct_to_next, "fold_han": self.fold_han,
                       "split_camel": self.split_camel, "letter_prefixes": self.letter_prefixes,
                       "letter_suffixes": self.letter_suffixes, "train_stats": getattr(self, "train_stats", None),
                       **self.core.to_dict()}, f, ensure_ascii=False)


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if d["type"] == "standard":
        return StandardBPE(CharBPE.from_dict(d), d["pattern"])
    if d["type"] in ("superbpe", "super_combinatorial"):
        from .superbpe import load_super
        return load_super(d)
    if d["type"] == "unrestricted":
        from .unrestricted import UnrestrictedBPE
        return UnrestrictedBPE(os.path.join(os.path.dirname(os.path.abspath(path)), d["model"]), d["alphabet"],
                               d.get("segmentation", "chunks"))
    return CombinatorialBPE(CharBPE.from_dict(d), d["prefixes"], d["suffixes"], d.get("fold_case", True),
                            d.get("punct_to_next", False), d.get("fold_han", False), d.get("split_camel", False),
                            d.get("letter_prefixes", ()), d.get("letter_suffixes", ()))
