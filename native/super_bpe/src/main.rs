//! Counting and SuperBPE-style stage-2 merge loop, for standard BPE and Combinatorial BPE.
//!
//! usage:
//!     super_bpe count bpe|cbpe TEXT OUT_PREFIX
//!     super_bpe stage2 bpe|cbpe COUNT_PREFIX STAGE1_JSON N_NEW OUT_JSON [EXTRA_STR]
//!
//! count bpe: GPT-2 pretokens (the regex of cbpe.tokenizers.GPT2_PAT) -> OUT.words.str, and the
//!     stage-2 chunks -> OUT.chunks.chk. A chunk is a maximal run of consecutive pretokens that are
//!     all "joinable": a letter run with an optional leading space, a single punctuation char with an
//!     optional leading space, or an English contraction ('s, 't, ...). This follows SuperBPE's
//!     stage-2 pretokenizer: words joined by single spaces or single punctuation chars form one
//!     pretoken; digits, runs of 2+ punctuation chars, newlines and runs of spaces split.
//! count cbpe: Combinatorial BPE units (cbpe.tokenizers.COMB_PAT: prefix, word, suffix | junk) ->
//!     OUT.words.str (words), OUT.pre.str, OUT.suf.str, OUT.junk.str (as CombinatorialBPE.train
//!     counts them), OUT.gaps.str, and OUT.phrases.chk: maximal runs of letter words where the gap
//!     between two words (the first one's suffix + the second one's prefix) is a single space, a
//!     single punctuation char, or one with a space on either side (` ?P? ?`, not two spaces). Digit words and junk
//!     split phrases, as in the bpe mode.
//! stage2: replay the stage-1 merges (STAGE1_JSON: {"alphabet": [...], "merges": [[a, b], ...]},
//!     already truncated to the transition point) on every word, then learn N_NEW more merges over
//!     the chunks (bpe) / phrases + EXTRA_STR strings (cbpe; words are case-folded as
//!     cbpe.tokenizers.normalise_char does). A pair is (left symbol, right symbol, gap): gap 0 =
//!     inside a word, else the gap between two words, so a cross-word merge in cbpe mode creates
//!     left + gap string + right. Same algorithm and tie-breaking as native/bpe_train (highest count,
//!     then the smallest packed (a, b, gap) key). Writes OUT_JSON: {"merges": [[a, gap|null, b,
//!     count]], "spellings": [[folded token, total, total not as stored, [[raw spelling, count], ...]]]} (cbpe: the raw
//!     spellings of every token that is not always written as stored, from the phrases).
//!
//! Binary tables (little endian): .str = u64 n, n x (u32 len, utf-8 bytes, u64 count);
//! .chk = u64 n, n x (u32 k, k x u32 item, u64 count); items are word ids, and in phrases the
//! gaps between them as 0x8000_0000 | gap id.
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufReader, BufWriter, Read, Write};

#[derive(Default)]
struct Fx(u64);
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        // splitmix64 finaliser: packed keys have structured low bits
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(b));
        }
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}
type Fast = BuildHasherDefault<Fx>;
type FMap<K, V> = HashMap<K, V, Fast>;

const GAP: u32 = 0x8000_0000;
const SENT: u32 = u32::MAX; // a char outside the alphabet: never merges

// ------------------------------------------------------------------------------------ io
fn write_str_table(path: &str, items: &[(&str, u64)]) {
    let mut w = BufWriter::new(File::create(path).unwrap());
    w.write_all(&(items.len() as u64).to_le_bytes()).unwrap();
    for (s, c) in items {
        w.write_all(&(s.len() as u32).to_le_bytes()).unwrap();
        w.write_all(s.as_bytes()).unwrap();
        w.write_all(&c.to_le_bytes()).unwrap();
    }
}

fn read_all(path: &str) -> Vec<u8> {
    let mut v = Vec::new();
    BufReader::new(File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"))).read_to_end(&mut v).unwrap();
    v
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Cur<'a> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.b[self.p..self.p + 4].try_into().unwrap());
        self.p += 4;
        v
    }
    fn u64(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.b[self.p..self.p + 8].try_into().unwrap());
        self.p += 8;
        v
    }
}

fn read_str_table(path: &str) -> Vec<(String, u64)> {
    let b = read_all(path);
    let mut c = Cur { b: &b, p: 0 };
    let n = c.u64() as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let l = c.u32() as usize;
        let s = String::from_utf8(c.b[c.p..c.p + l].to_vec()).unwrap();
        c.p += l;
        out.push((s, c.u64()));
    }
    out
}

/// calls f(items, count) for every chunk
fn for_chunks(path: &str, mut f: impl FnMut(&[u32], u64)) {
    let b = read_all(path);
    let mut c = Cur { b: &b, p: 0 };
    let n = c.u64() as usize;
    let mut items = Vec::new();
    for _ in 0..n {
        let k = c.u32() as usize;
        items.clear();
        for _ in 0..k {
            items.push(c.u32());
        }
        let cnt = c.u64();
        f(&items, cnt);
    }
}

fn write_chunks(path: &str, m: &FMap<Vec<u32>, u64>) {
    let mut w = BufWriter::new(File::create(path).unwrap());
    w.write_all(&(m.len() as u64).to_le_bytes()).unwrap();
    let mut keys: Vec<(&Vec<u32>, &u64)> = m.iter().collect();
    keys.sort_unstable();
    for (k, c) in keys {
        w.write_all(&(k.len() as u32).to_le_bytes()).unwrap();
        for x in k.iter() {
            w.write_all(&x.to_le_bytes()).unwrap();
        }
        w.write_all(&c.to_le_bytes()).unwrap();
    }
}

fn sorted_table<'a>(m: &FMap<&'a str, u64>) -> Vec<(&'a str, u64)> {
    let mut v: Vec<(&str, u64)> = m.iter().map(|(k, c)| (*k, *c)).collect();
    v.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    v
}

// --------------------------------------------------------------------------------- count
struct Interner<'a> {
    id: FMap<&'a str, u32>,
    strs: Vec<&'a str>,
    cnt: Vec<u64>,
}
impl<'a> Interner<'a> {
    fn new() -> Self {
        Interner { id: FMap::default(), strs: Vec::new(), cnt: Vec::new() }
    }
    fn add(&mut self, s: &'a str) -> u32 {
        let next = self.strs.len() as u32;
        let i = *self.id.entry(s).or_insert(next);
        if i == next {
            self.strs.push(s);
            self.cnt.push(0);
        }
        self.cnt[i as usize] += 1;
        i
    }
    fn write(&self, path: &str) {
        let v: Vec<(&str, u64)> = self.strs.iter().zip(&self.cnt).map(|(s, c)| (*s, *c)).collect();
        write_str_table(path, &v);
    }
}

fn flush(cur: &mut Vec<u32>, chunks: &mut FMap<Vec<u32>, u64>) {
    if cur.is_empty() {
        return;
    }
    if let Some(c) = chunks.get_mut(&cur[..]) {
        *c += 1;
    } else {
        chunks.insert(cur.clone(), 1);
    }
    cur.clear();
}

fn is_punct(c: char) -> bool {
    !(c.is_whitespace() || c.is_alphabetic() || c.is_numeric() || is_mark(c))
}

fn is_mark(c: char) -> bool {
    // \p{M}: approximated by the combining ranges the regex crate would match; only used to
    // classify single-char gaps / pretokens, where a mark is never a separator
    regex_is_mark(c)
}

fn regex_is_mark(c: char) -> bool {
    use std::sync::OnceLock;
    static RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = RE.get_or_init(|| regex::Regex::new(r"^\p{M}$").unwrap());
    let mut b = [0u8; 4];
    re.is_match(c.encode_utf8(&mut b))
}

/// ` ?P? ?`, non-empty, not two spaces: a single space, a single punctuation char, or one with spaces around it
fn gap_ok(g: &str) -> bool {
    let cs: Vec<char> = g.chars().collect();
    if cs.is_empty() || cs.len() > 3 {
        return false;
    }
    let mut i = 0;
    if cs[i] == ' ' {
        i += 1;
    }
    if i < cs.len() && cs[i] != ' ' {
        if !is_punct(cs[i]) {
            return false;
        }
        i += 1;
    }
    if i < cs.len() && cs[i] == ' ' && i > 0 && cs[i - 1] != ' ' {
        i += 1;
    }
    i == cs.len()
}

fn count(mode: &str, text_path: &str, out: &str) {
    // SUPER_RULES digits: number pretokens / digit words join chunks / phrases like words
    // (cbpe: a digit word next to a letter word needs no gap, as in "3D", "19th")
    let digits = std::env::var("SUPER_RULES").unwrap_or_default().split(',').any(|x| x == "digits");
    eprintln!("count {mode}: digits join phrases: {digits}");
    let text: &'static str = Box::leak(String::from_utf8(read_all(text_path)).unwrap().into_boxed_str());
    let t0 = std::time::Instant::now();
    let mut chunks: FMap<Vec<u32>, u64> = FMap::default();
    let mut cur: Vec<u32> = Vec::new();
    if mode == "bpe" {
        let pat = fancy_regex::Regex::new(
            r"'s|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+(?!\S)|\s+",
        )
        .unwrap();
        let join_re = regex::Regex::new(if digits {
            r"^(?: ?(?:[\p{L}\p{M}]+|\p{N}+|[^\s\p{L}\p{M}\p{N}])|'(?:s|t|re|ve|m|ll|d))$"
        } else {
            r"^(?: ?(?:[\p{L}\p{M}]+|[^\s\p{L}\p{M}\p{N}])|'(?:s|t|re|ve|m|ll|d))$"
        })
        .unwrap();
        let mut words = Interner::new();
        let mut joinable: Vec<bool> = Vec::new();
        let mut prev_join = false;
        let mut n = 0u64;
        for m in pat.find_iter(text) {
            let m = m.unwrap();
            let id = words.add(m.as_str());
            if id as usize == joinable.len() {
                joinable.push(join_re.is_match(m.as_str()));
            }
            let j = joinable[id as usize];
            if !(j && prev_join && !cur.is_empty()) {
                flush(&mut cur, &mut chunks);
            }
            cur.push(id);
            prev_join = j;
            n += 1;
            if n % 100_000_000 == 0 {
                eprintln!("  {n} pretokens, {} unique, {} chunks, {:.0}s", words.strs.len(), chunks.len(), t0.elapsed().as_secs_f64());
            }
        }
        flush(&mut cur, &mut chunks);
        eprintln!("{n} pretokens, {} unique, {} unique chunks, {:.0}s", words.strs.len(), chunks.len(), t0.elapsed().as_secs_f64());
        words.write(&format!("{out}.words.str"));
        write_chunks(&format!("{out}.chunks.chk"), &chunks);
    } else {
        let pat = regex::Regex::new(
            r"([^\p{L}\p{M}\p{N}]*)([\p{L}\p{M}]+|\p{N}+)([^\s\p{L}\p{M}\p{N}]*)|([^\p{L}\p{M}\p{N}]+)",
        )
        .unwrap();
        let mut words = Interner::new();
        let mut pre: FMap<&str, u64> = FMap::default();
        let mut suf: FMap<&str, u64> = FMap::default();
        let mut junk: FMap<&str, u64> = FMap::default();
        let mut gaps: FMap<String, (u32, u64)> = FMap::default();
        let mut prev_letter = false;
        let mut prev_suf: &str = "";
        let mut n = 0u64;
        let mut g = String::new();
        for c in pat.captures_iter(text) {
            if let Some(j) = c.get(4) {
                *junk.entry(j.as_str()).or_insert(0) += 1;
                flush(&mut cur, &mut chunks);
                prev_letter = false;
                continue;
            }
            let (p, w, s) = (c.get(1).unwrap().as_str(), c.get(2).unwrap().as_str(), c.get(3).unwrap().as_str());
            *pre.entry(p).or_insert(0) += 1;
            *suf.entry(s).or_insert(0) += 1;
            let wid = words.add(w);
            let letter = digits || !w.chars().next().unwrap().is_numeric();
            if letter {
                g.clear();
                g.push_str(prev_suf);
                g.push_str(p);
                if prev_letter && !cur.is_empty() && (gap_ok(&g) || (digits && g.is_empty())) {
                    let ng = gaps.len() as u32;
                    let e = gaps.entry(g.clone()).or_insert((ng, 0));
                    e.1 += 1;
                    cur.push(GAP | e.0);
                } else {
                    flush(&mut cur, &mut chunks);
                }
                cur.push(wid);
            } else {
                flush(&mut cur, &mut chunks);
            }
            prev_letter = letter;
            prev_suf = s;
            n += 1;
            if n % 100_000_000 == 0 {
                eprintln!("  {n} units, {} words, {} phrases, {:.0}s", words.strs.len(), chunks.len(), t0.elapsed().as_secs_f64());
            }
        }
        flush(&mut cur, &mut chunks);
        eprintln!("{n} units, {} unique words, {} unique phrases, {} gaps, {:.0}s", words.strs.len(), chunks.len(), gaps.len(), t0.elapsed().as_secs_f64());
        words.write(&format!("{out}.words.str"));
        write_str_table(&format!("{out}.pre.str"), &sorted_table(&pre));
        write_str_table(&format!("{out}.suf.str"), &sorted_table(&suf));
        write_str_table(&format!("{out}.junk.str"), &sorted_table(&junk));
        let mut gv: Vec<(&String, &(u32, u64))> = gaps.iter().collect();
        gv.sort_by_key(|(_, (i, _))| *i);
        let gv: Vec<(&str, u64)> = gv.iter().map(|(s, (_, c))| (s.as_str(), *c)).collect();
        write_str_table(&format!("{out}.gaps.str"), &gv);
        write_chunks(&format!("{out}.phrases.chk"), &chunks);
    }
}

// -------------------------------------------------------------------------------- stage 2
/// cbpe.tokenizers.normalise_char: lower-case only when the fold round-trips exactly
fn fold_char(c: char) -> char {
    let mut lo = c.to_lowercase();
    if let (Some(l), None) = (lo.next(), lo.next()) {
        if l != c {
            let mut up = l.to_uppercase();
            if let (Some(u), None) = (up.next(), up.next()) {
                if u == c {
                    return l;
                }
            }
        }
    }
    c
}

struct Stage1 {
    strs: Vec<String>,
    id: HashMap<String, u32>,
    ranks: FMap<(u32, u32), (u32, u32)>, // (a, b) -> (rank, result)
}

impl Stage1 {
    fn load(path: &str) -> Stage1 {
        let v: serde_json::Value = serde_json::from_slice(&read_all(path)).unwrap();
        let mut strs: Vec<String> = Vec::new();
        let mut id: HashMap<String, u32> = HashMap::new();
        for a in v["alphabet"].as_array().unwrap() {
            let s = a.as_str().unwrap().to_string();
            id.entry(s.clone()).or_insert(strs.len() as u32);
            strs.push(s);
        }
        let mut ranks = FMap::default();
        for (r, m) in v["merges"].as_array().unwrap().iter().enumerate() {
            let (a, b) = (m[0].as_str().unwrap(), m[1].as_str().unwrap());
            let s = format!("{a}{b}");
            let next = strs.len() as u32;
            let res = *id.entry(s.clone()).or_insert(next);
            strs.push(s);
            let key = (id[a], id[b]);
            ranks.entry(key).or_insert((r as u32, res));
        }
        Stage1 { strs, id, ranks }
    }

    /// CharBPE.split: repeatedly merge the lowest-rank pair, all its occurrences left to right
    fn encode(&self, w: &str, fold: bool) -> Vec<u32> {
        let mut s: Vec<u32> = w
            .chars()
            .map(|c| {
                let c = if fold { fold_char(c) } else { c };
                let mut b = [0u8; 4];
                *self.id.get(c.encode_utf8(&mut b) as &str).unwrap_or(&SENT)
            })
            .collect();
        loop {
            let mut best: Option<(u32, u32, usize)> = None;
            for i in 1..s.len() {
                if let Some(&(r, res)) = self.ranks.get(&(s[i - 1], s[i])) {
                    if best.map_or(true, |(br, _, _)| r < br) {
                        best = Some((r, res, i));
                    }
                }
            }
            let Some((_, res, bi)) = best else { break };
            let (a, b) = (s[bi - 1], s[bi]);
            let mut out = Vec::with_capacity(s.len());
            let mut i = 0;
            while i < s.len() {
                if i + 1 < s.len() && s[i] == a && s[i + 1] == b {
                    out.push(res);
                    i += 2;
                } else {
                    out.push(s[i]);
                    i += 1;
                }
            }
            s = out;
        }
        s
    }
}

#[inline]
fn key(a: u32, b: u32, g: u32) -> u64 {
    debug_assert!(a < (1 << 21) && b < (1 << 21) && g < (1 << 22));
    (a as u64) << 43 | (b as u64) << 22 | g as u64
}

const START: u8 = 1; // this symbol occurrence starts at the start of a word (pretoken / unit)
const END: u8 = 2; // ... ends at the end of a word

/// SUPER_RULES (comma list): cap4 = at most 4 words per token; colon = no token containing ": ";
/// whole = a cross-word merge only joins complete words (both sides start and end at word bounds)
struct Rules {
    max_words: usize,
    colon: bool,
    whole: bool,
}

impl Rules {
    fn from_env() -> Rules {
        let v = std::env::var("SUPER_RULES").unwrap_or_default();
        let has = |r: &str| v.split(',').any(|x| x == r);
        Rules { max_words: if has("cap4") { 4 } else { usize::MAX }, colon: has("colon"), whole: has("whole") }
    }
    /// rules that depend only on the merged string
    fn string_ok(&self, s: &str) -> bool {
        if self.colon && s.contains(": ") {
            return false;
        }
        if self.max_words < usize::MAX
            && s.split_whitespace().filter(|w| w.chars().any(|c| c.is_alphanumeric())).count() > self.max_words
        {
            return false;
        }
        true
    }
}

fn stage2(mode: &str, prefix: &str, stage1: &str, n_new: usize, out: &str, extra: Option<&str>) {
    let t0 = std::time::Instant::now();
    let rules = Rules::from_env();
    eprintln!("rules: max_words {} colon {} whole {}", rules.max_words, rules.colon, rules.whole);
    let cbpe = mode == "cbpe";
    let s1 = Stage1::load(stage1);
    let words = read_str_table(&format!("{prefix}.words.str"));
    // gap ids: 0 = inside a word; bpe: 1 = between two pretokens (empty string); cbpe: 1 + gap id
    let gap_strs: Vec<String> = if cbpe {
        let mut v = vec![String::new()];
        v.extend(read_str_table(&format!("{prefix}.gaps.str")).into_iter().map(|(s, _)| s));
        v
    } else {
        vec![String::new(), String::new()]
    };
    eprintln!("stage1: {} symbols; {} words; {:.0}s", s1.strs.len(), words.len(), t0.elapsed().as_secs_f64());
    // encode every word with the stage-1 merges (lazily: only words that occur in chunks)
    let mut enc: Vec<Option<Box<[u32]>>> = vec![None; words.len()];
    let chunk_path = format!("{prefix}.{}.chk", if cbpe { "phrases" } else { "chunks" });
    let mut syms: Vec<u32> = Vec::new();
    let mut gaps: Vec<u16> = Vec::new(); // gap id before each symbol
    let mut wf: Vec<u8> = Vec::new(); // START / END flags of each symbol occurrence
    assert!(gap_strs.len() < u16::MAX as usize);
    let mut start: Vec<u64> = Vec::new();
    let mut len: Vec<u32> = Vec::new();
    let mut cnt: Vec<i64> = Vec::new();
    for_chunks(&chunk_path, |items, c| {
        start.push(syms.len() as u64);
        let mut g = 0u32;
        for &it in items {
            if it & GAP != 0 {
                g = 1 + (it & !GAP);
                continue;
            }
            let e = enc[it as usize].get_or_insert_with(|| s1.encode(&words[it as usize].0, cbpe).into_boxed_slice());
            for (k, &s) in e.iter().enumerate() {
                syms.push(s);
                gaps.push(if k == 0 { g as u16 } else { 0 });
                wf.push(if k == 0 { START } else { 0 } | if k + 1 == e.len() { END } else { 0 });
            }
            g = if cbpe { 0 } else { 1 };
        }
        if let Some(f) = gaps.get_mut(start[start.len() - 1] as usize) {
            *f = 0;
        }
        len.push((syms.len() as u64 - start[start.len() - 1]) as u32);
        cnt.push(c as i64);
    });
    let n_phr = start.len();
    if let Some(x) = extra {
        for (s, c) in read_str_table(x) {
            start.push(syms.len() as u64);
            let e = s1.encode(&s, false);
            syms.extend(&e);
            gaps.extend(std::iter::repeat(0).take(e.len()));
            for k in 0..e.len() {
                wf.push(if k == 0 { START } else { 0 } | if k + 1 == e.len() { END } else { 0 });
            }
            len.push(e.len() as u32);
            cnt.push(c as i64);
        }
    }
    drop(enc);
    eprintln!("{} chunks ({} phrases), {} symbols; {:.0}s", start.len(), n_phr, syms.len(), t0.elapsed().as_secs_f64());

    // symbol strings (for the output) and char lengths
    let mut sym_str: Vec<String> = s1.strs.clone();
    let n1 = sym_str.len();
    assert!(n1 + n_new < (1 << 21));

    // may the pair ending at position i be merged here? (the whole-words rule is per occurrence)
    let whole = rules.whole;
    let occ_ok = move |g: u16, fl: u8, fr: u8| !whole || g == 0 || (fl & START != 0 && fr & END != 0);
    let mut banned: FMap<u64, ()> = FMap::default();
    let mut pc: FMap<u64, i64> = FMap::default();
    let mut wh: FMap<u64, Vec<u32>> = FMap::default();
    for c in 0..if n_new > 0 { start.len() } else { 0 } {
        let (s, l, f) = (start[c] as usize, len[c] as usize, cnt[c]);
        for i in s + 1..s + l {
            let (a, b) = (syms[i - 1], syms[i]);
            if a == SENT || b == SENT || !occ_ok(gaps[i], wf[i - 1], wf[i]) {
                continue;
            }
            let k = key(a, b, gaps[i] as u32);
            *pc.entry(k).or_insert(0) += f;
            let v = wh.entry(k).or_default();
            if v.last() != Some(&(c as u32)) {
                v.push(c as u32);
            }
        }
    }
    eprintln!("{} pairs; {:.0}s", pc.len(), t0.elapsed().as_secs_f64());
    let mut heap: BinaryHeap<(i64, Reverse<u64>)> = pc.iter().map(|(&k, &c)| (c, Reverse(k))).collect();
    let mut merges: Vec<(u32, u32, u32, i64)> = Vec::new();
    let mut touched: FMap<u64, i64> = FMap::default();
    let mut out_buf: Vec<(u32, u16, u8)> = Vec::new();
    while merges.len() < n_new {
        let Some((c, Reverse(k))) = heap.pop() else { break };
        let cur = *pc.get(&k).unwrap_or(&0);
        if cur <= 0 {
            continue;
        }
        if cur != c {
            heap.push((cur, Reverse(k)));
            continue;
        }
        let (a, b, g) = ((k >> 43) as u32, ((k >> 22) & ((1 << 21) - 1)) as u32, (k & ((1 << 22) - 1)) as u32);
        let z = sym_str.len() as u32;
        let merged = format!("{}{}{}", sym_str[a as usize], gap_strs[g as usize], sym_str[b as usize]);
        if !rules.string_ok(&merged) {
            pc.remove(&k);
            wh.remove(&k);
            banned.insert(k, ());
            continue;
        }
        sym_str.push(merged);
        merges.push((a, b, g, cur));
        if merges.len() % 10000 == 0 {
            eprintln!("  merge {} count {} {:?} {:.0}s", merges.len(), cur, sym_str[z as usize], t0.elapsed().as_secs_f64());
        }
        touched.clear();
        let mut list = wh.remove(&k).unwrap_or_default();
        list.sort_unstable();
        list.dedup();
        for &ci in &list {
            let ci = ci as usize;
            let (s, l, f) = (start[ci] as usize, len[ci] as usize, cnt[ci]);
            let found = (s + 1..s + l)
                .any(|i| syms[i - 1] == a && syms[i] == b && gaps[i] as u32 == g && occ_ok(gaps[i], wf[i - 1], wf[i]));
            if !found {
                continue;
            }
            for i in s + 1..s + l {
                if syms[i - 1] != SENT && syms[i] != SENT && occ_ok(gaps[i], wf[i - 1], wf[i]) {
                    *touched.entry(key(syms[i - 1], syms[i], gaps[i] as u32)).or_insert(0) -= f;
                }
            }
            out_buf.clear();
            let mut i = s;
            while i < s + l {
                if i + 1 < s + l
                    && syms[i] == a
                    && syms[i + 1] == b
                    && gaps[i + 1] as u32 == g
                    && occ_ok(gaps[i + 1], wf[i], wf[i + 1])
                {
                    out_buf.push((z, gaps[i], (wf[i] & START) | (wf[i + 1] & END)));
                    i += 2;
                } else {
                    out_buf.push((syms[i], gaps[i], wf[i]));
                    i += 1;
                }
            }
            for (j, &(x, gx, fx)) in out_buf.iter().enumerate() {
                syms[s + j] = x;
                gaps[s + j] = gx;
                wf[s + j] = fx;
            }
            len[ci] = out_buf.len() as u32;
            for j in 1..out_buf.len() {
                let (x, y, gy) = (out_buf[j - 1].0, out_buf[j].0, out_buf[j].1);
                if x == SENT || y == SENT || !occ_ok(gy, out_buf[j - 1].2, out_buf[j].2) {
                    continue;
                }
                let kk = key(x, y, gy as u32);
                if banned.contains_key(&kk) {
                    continue;
                }
                *touched.entry(kk).or_insert(0) += f;
                if x == z || y == z {
                    let v = wh.entry(kk).or_default();
                    if v.last() != Some(&(ci as u32)) {
                        v.push(ci as u32);
                    }
                }
            }
        }
        for (&kk, &d) in touched.iter() {
            if d == 0 {
                continue;
            }
            let e = pc.entry(kk).or_insert(0);
            *e += d;
            if d > 0 {
                heap.push((*e, Reverse(kk)));
            }
        }
        pc.remove(&k);
    }
    eprintln!("{} stage-2 merges; {:.0}s", merges.len(), t0.elapsed().as_secs_f64());

    // raw spellings of every token, from the phrases (cbpe)
    let mut spell: FMap<(u32, String), u64> = FMap::default();
    let mut total: Vec<u64> = vec![0; sym_str.len()];
    if cbpe {
        let sym_chars: Vec<usize> = sym_str.iter().map(|s| s.chars().count()).collect();
        let mut ci = 0usize;
        let mut raw: Vec<char> = Vec::new();
        for_chunks(&chunk_path, |items, c| {
            raw.clear();
            for &it in items {
                if it & GAP != 0 {
                    raw.extend(gap_strs[1 + (it & !GAP) as usize].chars());
                } else {
                    raw.extend(words[it as usize].0.chars());
                }
            }
            let (s, l) = (start[ci] as usize, len[ci] as usize);
            let mut p = 0usize;
            for i in s..s + l {
                let x = syms[i];
                let n = if x == SENT { 1 } else { sym_chars[x as usize] };
                if i > s && gaps[i] != 0 {
                    p += gap_strs[gaps[i] as usize].chars().count();
                }
                if x != SENT {
                    total[x as usize] += c;
                    let r: String = raw[p..p + n].iter().collect();
                    if r != sym_str[x as usize] {
                        *spell.entry((x, r)).or_insert(0) += c;
                    }
                }
                p += n;
            }
            assert_eq!(p, raw.len(), "spelling walk out of step");
            ci += 1;
        });
    }
    let mut by_sym: FMap<u32, Vec<(String, u64)>> = FMap::default();
    for ((x, r), c) in spell {
        by_sym.entry(x).or_default().push((r, c));
    }
    let mut spellings = Vec::new();
    let mut keys: Vec<u32> = by_sym.keys().copied().collect();
    keys.sort_unstable();
    for x in keys {
        let mut v = by_sym.remove(&x).unwrap();
        v.sort_by(|p, q| q.1.cmp(&p.1).then(p.0.cmp(&q.0)));
        let other: u64 = v.iter().map(|p| p.1).sum();
        v.truncate(12);
        let v: Vec<serde_json::Value> = v.into_iter().map(|(r, c)| serde_json::json!([r, c])).collect();
        spellings.push(serde_json::json!([sym_str[x as usize], total[x as usize], other, v]));
    }
    let ms: Vec<serde_json::Value> = merges
        .iter()
        .map(|&(a, b, g, c)| {
            let gs = if g == 0 { serde_json::Value::Null } else { serde_json::json!(gap_strs[g as usize]) };
            serde_json::json!([sym_str[a as usize], gs, sym_str[b as usize], c])
        })
        .collect();
    let doc = serde_json::json!({"merges": ms, "spellings": spellings});
    serde_json::to_writer(BufWriter::new(File::create(out).unwrap()), &doc).unwrap();
    eprintln!("done; {:.0}s", t0.elapsed().as_secs_f64());
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("count") => count(&a[2], &a[3], &a[4]),
        Some("stage2") => stage2(&a[2], &a[3], &a[4], a[5].parse().unwrap(), &a[6], a.get(7).map(|s| s.as_str())),
        _ => {
            eprintln!("usage: super_bpe count bpe|cbpe TEXT OUT | stage2 bpe|cbpe PREFIX STAGE1_JSON N_NEW OUT_JSON [EXTRA_STR]");
            std::process::exit(2);
        }
    }
}
