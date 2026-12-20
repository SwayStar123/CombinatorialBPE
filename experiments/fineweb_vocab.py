"""Vocabulary-size scaling of bytes per token on FineWeb-Edu: standard BPE, SuperBPE, restricted
Combinatorial BPE and Super Combinatorial BPE (cbpe/superbpe.py), at V = 8k ... 512k.

Text from experiments/fineweb_prep.py. Every size V counts all embedding rows plus 1 EOS row:
standard BPE has V - 1 entries; Combinatorial BPE has |variations| + |prefixes| + |core| +
|suffixes| = V - 1. Bytes per token on the held-out documents counts 1 EOS token per document
(bytes_per_token) and also reports it without EOS (bytes_per_token_noeos). Every encoding is
checked to decode back to the document.

SuperBPE and Super-CBPE switch to stage 2 at t = round(f * V) rows (--f, default 0.9; SuperBPE's
128k release inherits 100k = 78% of its merges from stage 1, its paper's best 200k model uses 180k).

    python experiments/fineweb_vocab.py count  --tag full --text data/fineweb/train.txt
    python experiments/fineweb_vocab.py train  --tag full --methods bpe,superbpe,cbpe,supercbpe
    python experiments/fineweb_vocab.py eval   --tag full --methods bpe,superbpe,cbpe,supercbpe
    -> data/fineweb/tok/<tag>/<method>_<V>.json, results/fineweb_vocab_<tag>.json
"""
import argparse
import inspect
import json
import multiprocessing as mp
import os
import struct
import subprocess
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
from cbpe import load  # noqa: E402
from cbpe.bpe import N_BYTES, CharBPE  # noqa: E402
from cbpe.superbpe import DEFAULT_RULES, RULES, SuperBPE, SuperCombinatorialBPE, choose_spelling  # noqa: E402
from cbpe.tokenizers import CAMEL_SPLIT, CombinatorialBPE, StandardBPE, fold_char  # noqa: E402

DATA = os.path.join(ROOT, "data", "fineweb")
BIN = os.path.join(ROOT, "native", "super_bpe", "target", "release", "super_bpe")
SIZES = [8192, 16384, 32768, 65536, 131072, 262144, 524288]
MIN_CHAR_FREQ = 20
VMAX = 0  # --vmax: shared pass-1 / max-size BPE are built for at least this size (parallel per-size runs)


def read_str(path):
    b = open(path, "rb").read()
    n = struct.unpack_from("<Q", b)[0]
    o, out = 8, Counter()
    for _ in range(n):
        ln = struct.unpack_from("<I", b, o)[0]
        o += 4
        s = b[o:o + ln].decode("utf-8")
        o += ln
        out[s] += struct.unpack_from("<Q", b, o)[0]
        o += 8
    return out


def write_str(path, counts):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(counts)))
        for s, c in counts.items():
            e = s.encode("utf-8")
            f.write(struct.pack("<I", len(e)) + e + struct.pack("<Q", c))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def check_size(tok, V):
    if tok.vocab_size != V - 1:
        log(f"WARNING: {type(tok).__name__} has {tok.vocab_size} rows, not {V - 1} (merges ran out?)",
            getattr(tok, "sizes", ""))


def run(cmd, env=None):
    log("$", " ".join(cmd), (env or {}).get("SUPER_RULES", ""))
    subprocess.run(cmd, check=True, env=env)


# ------------------------------------------------------------------------------------- train
def settings():
    """what every cached file in a tokenizer directory depends on (pass-1 counts, trained tokenizers)"""
    affix = {k: v.default for k, v in inspect.signature(CombinatorialBPE.candidates).parameters.items()
             if k != "counts"}  # follows the library defaults (e.g. the affix cap) when they change
    return {"min_char_freq": MIN_CHAR_FREQ, **affix}


def tokdir(tag):
    """the tokenizer directory of a tag, stamped with settings(); cached pass-1 files and tokenizers are
    reused only while the stamp matches, so a settings change never mixes old and new files"""
    d = os.path.join(DATA, "tok", tag)
    os.makedirs(d, exist_ok=True)
    stamp = os.path.join(d, "settings.json")
    if os.path.exists(stamp):
        old = json.load(open(stamp))
        if old != settings():
            sys.exit(f"{d} was built with {old}, not {settings()}: move it away to rebuild")
    elif any(n.endswith(".json") for n in os.listdir(d)):
        sys.exit(f"{d} has tokenizers but no settings.json (built before settings were recorded): "
                 "move it away to rebuild")
    else:
        json.dump(settings(), open(stamp + f".{os.getpid()}", "w"))
        os.replace(stamp + f".{os.getpid()}", stamp)
    return d


def cnt(tag, mode, rules=()):
    """count files; rule "digits" changes the chunks / phrases (digits join them), so it has its own"""
    return os.path.join(DATA, "counts", f"{tag}_{mode}" + ("_digits" if "digits" in rules else ""))


def train_bpe(tag, sizes):
    """One standard BPE at the largest size (VMAX); smaller ones are its prefixes (BPE is prefix-closed)."""
    path = os.path.join(tokdir(tag), "bpe_max.json")
    vmax = max(max(sizes), VMAX)
    if os.path.exists(path):
        tok = load(path)
        if tok.vocab_size >= vmax - 1:
            return tok
    words = read_str(cnt(tag, "bpe") + ".words.str")
    log(f"bpe: {len(words):,} unique pretokens")
    tok = StandardBPE(CharBPE.train(words, vmax - 1, MIN_CHAR_FREQ), "gpt2")
    tok.save(path)
    log(f"bpe: alphabet {len(tok.bpe.alphabet)}, {len(tok.bpe.merges)} merges")
    return tok


def bpe_at(bpe_max: StandardBPE, V):
    n = V - 1 - N_BYTES - len(bpe_max.bpe.alphabet)
    assert 0 <= n <= len(bpe_max.bpe.merges), (V, n)
    return StandardBPE(bpe_max.bpe.truncated(n), "gpt2")


def stage1_json(path, core: CharBPE):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"alphabet": core.alphabet, "merges": core.merges}, f, ensure_ascii=False)


def variant(m, f, rules):
    """result / file name of a super variant: superbpe_f0.9, supercbpe_f0.9_digits, supercbpe_f0.9_whole-digits"""
    return f"{m}_f{f}" + (f"_{'-'.join(rules)}" if rules else "")


def stage2_env(rules):
    return {**os.environ, "SUPER_RULES": ",".join(rules)}


def train_superbpe(tag, sizes, f, rules=DEFAULT_RULES):
    bpe_max = train_bpe(tag, sizes)
    for V in sizes:
        out = os.path.join(tokdir(tag), f"{variant('superbpe', f, rules)}_{V}.json")
        if os.path.exists(out):
            continue
        T = round(f * V)
        s1 = bpe_at(bpe_max, T).bpe
        tmp = out + ".stage1.json"
        stage1_json(tmp, s1)
        run([BIN, "stage2", "bpe", cnt(tag, "bpe", rules), tmp, str(V - T), out + ".stage2.json"], stage2_env(rules))
        m2 = json.load(open(out + ".stage2.json", encoding="utf-8"))["merges"]
        tok = SuperBPE(s1, [tuple(m) for m in m2], T, rules)
        check_size(tok, V)
        tok.save(out)
        for p in (tmp, out + ".stage2.json"):
            os.remove(p)
        log(f"superbpe V={V} t={T}: {len(m2)} stage-2 merges; examples",
            [a + (g or "") + b for a, g, b, _ in m2[:12]])


def cbpe_counts(tag, split_camel):
    words = read_str(cnt(tag, "cbpe") + ".words.str")
    pre = read_str(cnt(tag, "cbpe") + ".pre.str")
    suf = read_str(cnt(tag, "cbpe") + ".suf.str")
    junk = read_str(cnt(tag, "cbpe") + ".junk.str")
    if split_camel:
        wc = Counter()
        for w, c in words.items():
            for p in CAMEL_SPLIT.split(w):
                wc[p] += c
        words = wc
    return words, pre, suf, junk


def pass1(tag, name, counts, n_var, Vmax):
    """pass-1 core merge counts at the largest budget, shared by all sizes"""
    path = os.path.join(tokdir(tag), f"{name}_pass1.json")
    Vmax = max(Vmax, VMAX)
    if os.path.exists(path):
        d = json.load(open(path))
        if d.get("vmax", 0) >= Vmax:
            return d["merge_counts"], d["n_alphabet"]
    words, pre, suf, junk = counts
    p_cand, s_cand = CombinatorialBPE.candidates(pre), CombinatorialBPE.candidates(suf)
    p2id = {a: i + 1 for i, (a, _) in enumerate(p_cand)}
    s2id = {a: i + 1 for i, (a, _) in enumerate(s_cand)}
    corpus = CombinatorialBPE._core_corpus(words, pre, suf, junk, p2id, s2id)
    core = CharBPE.train(corpus, Vmax - 1 - n_var - 2, MIN_CHAR_FREQ)
    json.dump({"merge_counts": core.merge_counts, "n_alphabet": len(core.alphabet), "vmax": Vmax}, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    return core.merge_counts, len(core.alphabet)


def train_cbpe(tag, sizes):
    counts = cbpe_counts(tag, split_camel=True)
    p1 = None
    for V in sizes:
        out = os.path.join(tokdir(tag), f"cbpe_{V}.json")
        if os.path.exists(out):
            continue
        p1 = p1 or pass1(tag, "cbpe", counts, 3, max(sizes))
        tok = CombinatorialBPE.train_from_counts(*counts, V - 1, MIN_CHAR_FREQ, split_camel=True, pass1=p1)
        check_size(tok, V)
        tok.save(out)
        log(f"cbpe V={V}: {tok.sizes}")


def train_supercbpe(tag, sizes, f, rules=DEFAULT_RULES):
    counts = cbpe_counts(tag, split_camel=False)
    words, pre, suf, junk = counts
    n_var = SuperCombinatorialBPE.N_VAR
    p1 = None
    for V in sizes:
        out = os.path.join(tokdir(tag), f"{variant('supercbpe', f, rules)}_{V}.json")
        if os.path.exists(out):
            continue
        p1 = p1 or pass1(tag, "supercbpe", counts, n_var, max(sizes))
        p_cand, s_cand = CombinatorialBPE.candidates(pre), CombinatorialBPE.candidates(suf)
        n_p, n_s, _ = CombinatorialBPE.learned_split(p1[0], p1[1], p_cand, s_cand, V - 1 - n_var - 2)
        prefixes = [""] + [a for a, _ in p_cand[:n_p]]
        suffixes = [""] + [a for a, _ in s_cand[:n_s]]
        p2id = {a: i for i, a in enumerate(prefixes) if a}
        s2id = {a: i for i, a in enumerate(suffixes) if a}
        core_total = V - 1 - n_var - len(prefixes) - len(suffixes)
        T = round(f * V)
        n_new = V - T
        corpus = CombinatorialBPE._core_corpus(words, pre, suf, junk, p2id, s2id)
        core1 = CharBPE.train(corpus, core_total - n_new, MIN_CHAR_FREQ)
        # stage 2 sees the phrases (letter words, from the counts) plus everything else the core encodes
        # (rule "digits": digit words are in the phrases already)
        digits = Counter() if "digits" in rules else Counter({w: c for w, c in words.items() if w[0].isnumeric()})
        extra = CombinatorialBPE._core_corpus(digits, pre, suf, junk, p2id, s2id)
        tmp = out + ".stage1.json"
        stage1_json(tmp, core1)
        write_str(out + ".extra.str", extra)
        run([BIN, "stage2", "cbpe", cnt(tag, "cbpe", rules), tmp, str(n_new), out + ".stage2.json", out + ".extra.str"],
            stage2_env(rules))
        d = json.load(open(out + ".stage2.json", encoding="utf-8"))
        m2 = [tuple(m) for m in d["merges"]]
        tok = SuperCombinatorialBPE(core1, m2, prefixes, suffixes, {}, T, rules)
        spelling = {}
        for folded, total, other, sp in d["spellings"]:
            cid = tok.tok2id.get(folded)
            if cid is None:
                continue
            s = choose_spelling(folded, total, other, sp)
            if s != folded:
                spelling[cid] = s
        tok = SuperCombinatorialBPE(core1, m2, prefixes, suffixes, spelling, T, rules)
        tok.train_stats = {**CombinatorialBPE.split_stats(p_cand, s_cand, n_p, n_s, p1[0], core1),
                           "stage2_merges": len(m2), "last_stage2_merge_count": m2[-1][3] if m2 else None}
        check_size(tok, V)
        tok.save(out)
        for p in (tmp, out + ".extra.str", out + ".stage2.json"):
            os.remove(p)
        multi = [tok.stored(i) for i in range(len(tok.vocab) - len(m2), len(tok.vocab)) if " " in str(tok.vocab[i])]
        log(f"supercbpe V={V} t={T}: {tok.sizes}; {len(spelling)} stored spellings differ from lower case; "
            f"{len(m2)} stage-2 merges, {len(multi)} multi-word cores, e.g. {multi[:15]}")


# -------------------------------------------------------------------------------------- eval
_TOK = None


def _enc(doc):
    ids = _TOK.encode(doc)
    return len(ids), _TOK.decode(ids) == doc


def evaluate(path, docs, procs):
    global _TOK
    _TOK = load(path)
    nbytes = sum(len(d.encode("utf-8")) for d in docs)
    with mp.get_context("fork").Pool(procs) as pool:
        res = pool.map(_enc, docs, chunksize=50)
    ntok = sum(n for n, _ in res)
    bad = sum(1 for _, ok in res if not ok)
    t = _TOK
    if isinstance(t, StandardBPE):
        base = N_BYTES + len(t.bpe.alphabet) + 1
    elif isinstance(t, SuperBPE):
        base = N_BYTES + len(t.stage1.alphabet) + 1
    elif isinstance(t, SuperCombinatorialBPE):
        base = t.N_VAR + 2 + N_BYTES + len(t.stage1.alphabet) + 1
    else:
        base = t.sizes["variation"] + 2 + N_BYTES + len(t.core.alphabet) + 1
    return {"bytes": nbytes, "tokens": ntok, "docs": len(docs), "lossless_failures": bad, "base_rows": base,
            "rows": t.vocab_size + 1,
            "bytes_per_token": nbytes / (ntok + len(docs)), "bytes_per_token_noeos": nbytes / ntok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["count", "pass1", "train", "eval"])
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--text", default=os.path.join(DATA, "train.txt"))
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--methods", default="bpe,superbpe,cbpe,supercbpe")
    ap.add_argument("--f", type=float, default=0.9)
    ap.add_argument("--val_docs", type=int, default=10_000)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--vmax", type=int, default=0)
    ap.add_argument("--rules", default="digits",
                    help="stage-2 rules for the super variants (whole,digits); 'none' for none")
    a = ap.parse_args()
    global VMAX
    VMAX = a.vmax
    sizes = [int(s) for s in a.sizes.split(",")]
    rules = tuple(r for r in RULES if r in a.rules.split(","))
    methods = a.methods.split(",")
    if a.step == "count":
        os.makedirs(os.path.join(DATA, "counts"), exist_ok=True)
        # plain counts always (BPE and restricted CBPE use them), digits counts too when that rule is on
        for r in {(), rules if "digits" in rules else ()}:
            for mode in ("bpe", "cbpe"):
                if not os.path.exists(cnt(a.tag, mode, r) + ".words.str"):
                    run([BIN, "count", mode, a.text, cnt(a.tag, mode, r)], stage2_env(r))
    elif a.step == "pass1":  # shared state for parallel per-size training runs
        train_bpe(a.tag, sizes)
        pass1(a.tag, "cbpe", cbpe_counts(a.tag, True), 3, max(sizes))
        pass1(a.tag, "supercbpe", cbpe_counts(a.tag, False), SuperCombinatorialBPE.N_VAR, max(sizes))
    elif a.step == "train":
        for m in methods:
            t0 = time.time()
            {"bpe": lambda: train_bpe(a.tag, sizes), "superbpe": lambda: train_superbpe(a.tag, sizes, a.f, rules),
             "cbpe": lambda: train_cbpe(a.tag, sizes), "supercbpe": lambda: train_supercbpe(a.tag, sizes, a.f, rules)}[m]()
            log(f"{m} trained in {time.time() - t0:.0f}s")
    else:
        docs = json.load(open(os.path.join(DATA, "val.json"), encoding="utf-8"))[:a.val_docs]
        out = os.path.join(ROOT, "results", f"fineweb_vocab_{a.tag}.json")
        res = json.load(open(out)) if os.path.exists(out) else {}
        for m in methods:
            name = m if m in ("bpe", "cbpe") else variant(m, a.f, rules)
            for V in sizes:
                if str(V) in res.get(name, {}):
                    continue
                t0 = time.time()
                if m == "bpe":
                    path = os.path.join(tokdir(a.tag), f"bpe_{V}.json")
                    if not os.path.exists(path):
                        bpe_at(load(os.path.join(tokdir(a.tag), "bpe_max.json")), V).save(path)
                else:
                    path = os.path.join(tokdir(a.tag), f"{name}_{V}.json")
                if not os.path.exists(path):
                    log(f"skip {name} V={V}: not trained")
                    continue
                r = evaluate(path, docs, a.procs)
                res.setdefault(name, {})[str(V)] = r
                json.dump(res, open(out, "w"), indent=1)
                log(f"{name} V={V}: {r['bytes_per_token']:.4f} B/tok (no EOS {r['bytes_per_token_noeos']:.4f}), "
                    f"lossless failures {r['lossless_failures']}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
