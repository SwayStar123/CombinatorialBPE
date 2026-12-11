//! Byte-level vocabulary learning with no pretokenization ("vocabulary repair").
//!
//! A vocabulary is the 256 single bytes plus learned byte strings of at most L bytes. Text is
//! encoded with the minimum number of tokens (dynamic programming; ties: the longest first token),
//! so encoding never depends on how the vocabulary was built.
//!
//! Learning, on the training text cut into ~1 MB chunks at newlines:
//!   * forward d[i] (fewest tokens for the chunk up to byte i) and backward e[i] (from byte i to the
//!     end) give the exact gain of adding one string s for one occurrence [i, j):
//!     max(0, D - d[i] - 1 - e[j]), D = e[0]. This holds for any i, j, also inside current tokens,
//!     so a candidate may move existing token boundaries.
//!   * grow: propose concatenations of 2..4 adjacent tokens of the current segmentation (sample),
//!     score the best proposals by exact gains (larger sample), add the best batch; repeat.
//!     Writes a snapshot at each requested size.
//!   * swap (repair) at a fixed size: estimate each learned token's removal loss
//!     (usage x (tokens needed without it - 1)), pair the lowest-loss tokens with the highest-gain
//!     candidates while gain > loss, and keep the exchange only if the exact token count of the
//!     optimisation text goes down (else retry with half as many swaps).
//!
//! usage:
//!   vocab_repair grow TEXT OUTDIR SIZE[,SIZE...]     (sizes = embedding rows: 256 bytes + learned + EOS)
//!   vocab_repair swap TEXT SNAPSHOT.json OUT.json ROUNDS
//!   vocab_repair eval VOCAB.json VAL.json            (VAL: JSON list of documents)
//! env: RP_L (max token bytes, 64), RP_GROW (batch as a fraction of the learned size, 0.1),
//!      RP_GROW_BIG (the fraction from RP_GROW_BIG_AT rows on: 0.25 from 16384),
//!      RP_PROP (proposal sample, 0.05), RP_GAIN (gain sample, 0.2), RP_OPT (swap acceptance sample, 1.0),
//!      RP_SWAP (max swaps per round as a fraction of the vocabulary, 0.02)
use ahash::AHashMap;
use rayon::prelude::*;
use std::io::Write;

const NONE: u32 = u32::MAX;
const SHARDS: usize = 64; // proposal maps are sharded by hash so merging and filtering run in parallel

fn shard(s: &[u8]) -> usize {
    (ahash::RandomState::with_seeds(1, 2, 3, 4).hash_one(s) >> 58) as usize
}

fn envf(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn log(msg: String) {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    eprintln!("[{:02}:{:02}:{:02}] {msg}", (t / 3600) % 24, (t / 60) % 60, t % 60);
}

// ------------------------------------------------------------------------------------------ trie
struct Trie {
    kids: AHashMap<u64, u32>,
    term: Vec<u32>, // token index ending at this node, or NONE
}

impl Trie {
    fn new(tokens: &[Vec<u8>]) -> Trie {
        let mut t = Trie { kids: AHashMap::with_capacity(tokens.len() * 4), term: vec![NONE] };
        for (k, s) in tokens.iter().enumerate() {
            let mut node = 0u32;
            for &b in s {
                let key = (node as u64) << 8 | b as u64;
                node = match t.kids.get(&key) {
                    Some(&c) => c,
                    None => {
                        let c = t.term.len() as u32;
                        t.term.push(NONE);
                        t.kids.insert(key, c);
                        c
                    }
                };
            }
            if t.term[node as usize] == NONE {
                t.term[node as usize] = k as u32;
            }
        }
        t
    }

    /// every token that is a prefix of s: f(length, token index)
    #[inline]
    fn walk(&self, s: &[u8], mut f: impl FnMut(usize, u32)) {
        let mut node = 0u32;
        for (k, &b) in s.iter().enumerate() {
            match self.kids.get(&((node as u64) << 8 | b as u64)) {
                Some(&c) => node = c,
                None => return,
            }
            let t = self.term[node as usize];
            if t != NONE {
                f(k + 1, t);
            }
        }
    }

    fn get(&self, s: &[u8]) -> u32 {
        let mut r = NONE;
        self.walk(s, |l, t| {
            if l == s.len() {
                r = t
            }
        });
        r
    }
}

// -------------------------------------------------------------------------------- segmentation
/// matches, backward e, forward d and the chosen path of one chunk
struct Seg {
    off: Vec<u32>,
    mlen: Vec<u8>,
    mtok: Vec<u32>,
    e: Vec<u32>,
    d: Vec<u32>,
    path: Vec<(u32, u32)>, // (start, token)
}

impl Seg {
    fn new() -> Seg {
        Seg { off: vec![], mlen: vec![], mtok: vec![], e: vec![], d: vec![], path: vec![] }
    }

    fn run(&mut self, v: &Trie, s: &[u8], maxlen: usize, need_d: bool) {
        let n = s.len();
        self.off.clear();
        self.mlen.clear();
        self.mtok.clear();
        for i in 0..n {
            self.off.push(self.mlen.len() as u32);
            let (ml, mt) = (&mut self.mlen, &mut self.mtok);
            v.walk(&s[i..(i + maxlen).min(n)], |l, t| {
                ml.push(l as u8);
                mt.push(t);
            });
        }
        self.off.push(self.mlen.len() as u32);
        self.e.clear();
        self.e.resize(n + 1, 0);
        for i in (0..n).rev() {
            let mut best = u32::MAX;
            for m in self.off[i] as usize..self.off[i + 1] as usize {
                best = best.min(self.e[i + self.mlen[m] as usize]);
            }
            self.e[i] = best + 1; // a single byte always matches
        }
        if need_d {
            self.d.clear();
            self.d.resize(n + 1, u32::MAX);
            self.d[0] = 0;
            for i in 0..n {
                let di = self.d[i] + 1;
                for m in self.off[i] as usize..self.off[i + 1] as usize {
                    let j = i + self.mlen[m] as usize;
                    if di < self.d[j] {
                        self.d[j] = di;
                    }
                }
            }
        }
        self.path.clear();
        let mut i = 0;
        while i < n {
            let (mut bl, mut bt) = (0usize, NONE);
            for m in self.off[i] as usize..self.off[i + 1] as usize {
                let l = self.mlen[m] as usize;
                if self.e[i + l] + 1 == self.e[i] && l > bl {
                    bl = l;
                    bt = self.mtok[m];
                }
            }
            self.path.push((i as u32, bt));
            i += bl;
        }
    }
}

// --------------------------------------------------------------------------------------- sweeps
struct Acc {
    cost: u64,
    bytes: u64,
    usage: Vec<u64>,
    gains: Vec<u64>,
    props: Vec<AHashMap<&'static [u8], u64>>,
}

struct Sweep<'a> {
    v: &'a Trie,
    nv: usize,
    usage: bool,
    cand: Option<(&'a Trie, usize)>,
    propose: bool,
    maxlen: usize,
}

fn sweep(text: &'static [u8], chunks: &[(usize, usize)], w: &Sweep) -> Acc {
    let new = || Acc {
        cost: 0,
        bytes: 0,
        usage: if w.usage { vec![0; w.nv] } else { vec![] },
        gains: w.cand.map_or(vec![], |(_, n)| vec![0; n]),
        props: if w.propose { (0..SHARDS).map(|_| AHashMap::new()).collect() } else { vec![] },
    };
    chunks
        .par_iter()
        .fold(
            || (new(), Seg::new()),
            |(mut acc, mut seg), &(a, b)| {
                let s = &text[a..b];
                seg.run(w.v, s, w.maxlen, w.cand.is_some());
                let dtot = seg.e[0] as i64;
                acc.cost += dtot as u64;
                acc.bytes += s.len() as u64;
                if w.usage {
                    for &(_, t) in &seg.path {
                        acc.usage[t as usize] += 1;
                    }
                }
                if let Some((ct, _)) = w.cand {
                    for i in 0..s.len() {
                        let di = seg.d[i] as i64;
                        let (e, gains) = (&seg.e, &mut acc.gains);
                        ct.walk(&s[i..(i + w.maxlen).min(s.len())], |l, c| {
                            let g = dtot - di - 1 - e[i + l] as i64;
                            if g > 0 {
                                gains[c as usize] += g as u64;
                            }
                        });
                    }
                }
                if w.propose {
                    let p = &seg.path;
                    for q in 0..p.len() {
                        let st = p[q].0 as usize;
                        for k in 2..=4usize {
                            if q + k > p.len() {
                                break;
                            }
                            let en = if q + k < p.len() { p[q + k].0 as usize } else { s.len() };
                            if en - st > w.maxlen {
                                break;
                            }
                            let key: &'static [u8] = &text[a + st..a + en];
                            *acc.props[shard(key)].entry(key).or_insert(0) += (k - 1) as u64;
                        }
                    }
                }
                (acc, seg)
            },
        )
        .map(|(acc, _)| acc)
        .reduce(new, |mut x, mut y| {
            x.cost += y.cost;
            x.bytes += y.bytes;
            for (a, b) in x.usage.iter_mut().zip(&y.usage) {
                *a += b;
            }
            for (a, b) in x.gains.iter_mut().zip(&y.gains) {
                *a += b;
            }
            x.props.par_iter_mut().zip(y.props.par_iter_mut()).for_each(|(a, b)| {
                if a.len() < b.len() {
                    std::mem::swap(a, b);
                }
                for (k, c) in b.drain() {
                    *a.entry(k).or_insert(0) += c;
                }
            });
            x
        })
}

// ---------------------------------------------------------------------------------------- state
struct Model {
    learned: Vec<Vec<u8>>,
    maxlen: usize,
}

impl Model {
    fn tokens(&self) -> Vec<Vec<u8>> {
        let mut t: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        t.extend(self.learned.iter().cloned());
        t
    }
    fn rows(&self) -> usize {
        256 + self.learned.len() + 1
    }
    fn save(&self, path: &str, extra: serde_json::Value) {
        let hex: Vec<String> = self.learned.iter().map(|s| s.iter().map(|b| format!("{b:02x}")).collect()).collect();
        let doc = serde_json::json!({"type": "repair", "max_len": self.maxlen, "learned_hex": hex, "info": extra});
        let tmp = format!("{path}.tmp");
        serde_json::to_writer(std::io::BufWriter::new(std::fs::File::create(&tmp).unwrap()), &doc).unwrap();
        std::fs::rename(tmp, path).unwrap();
    }
    fn load(path: &str) -> Model {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let learned = v["learned_hex"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                let h = h.as_str().unwrap().as_bytes();
                (0..h.len() / 2).map(|k| u8::from_str_radix(std::str::from_utf8(&h[2 * k..2 * k + 2]).unwrap(), 16).unwrap()).collect()
            })
            .collect();
        Model { learned, maxlen: v["max_len"].as_u64().unwrap() as usize }
    }
}

fn load_text(path: &str) -> (&'static [u8], Vec<(usize, usize)>) {
    let text: &'static [u8] = Box::leak(std::fs::read(path).unwrap().into_boxed_slice());
    let mut chunks = vec![];
    let mut a = 0;
    while a < text.len() {
        let mut b = (a + (1 << 20)).min(text.len());
        while b < text.len() && text[b - 1] != b'\n' {
            b += 1;
        }
        chunks.push((a, b));
        a = b;
    }
    (text, chunks)
}

fn sample(chunks: &[(usize, usize)], frac: f64, salt: u64) -> Vec<(usize, usize)> {
    if frac >= 1.0 {
        return chunks.to_vec();
    }
    chunks
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            let mut h = (*i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15) ^ salt;
            h ^= h >> 31;
            h = h.wrapping_mul(0xBF58476D1CE4E5B9);
            h ^= h >> 29;
            (h % 1_000_000) as f64 / 1e6 < frac
        })
        .map(|(_, c)| *c)
        .collect()
}

/// propose (on `prop`), then score the best `m` proposals by exact gains (on `gain`)
fn candidates(
    text: &'static [u8],
    v: &Trie,
    nv: usize,
    prop: &[(usize, usize)],
    gain: &[(usize, usize)],
    m: usize,
    maxlen: usize,
    usage: bool,
) -> (Vec<(&'static [u8], u64)>, Acc) {
    let t0 = std::time::Instant::now();
    let a = sweep(text, prop, &Sweep { v, nv, usage: false, cand: None, propose: true, maxlen });
    let t1 = t0.elapsed().as_secs_f64();
    let mut props: Vec<(&'static [u8], u64)> =
        a.props.into_par_iter().flat_map_iter(|sh| sh.into_iter().filter(|(s, _)| v.get(s) == NONE)).collect();
    let by = |x: &(&'static [u8], u64), y: &(&'static [u8], u64)| y.1.cmp(&x.1).then(x.0.cmp(y.0));
    if props.len() > m {
        props.select_nth_unstable_by(m, by);
        props.truncate(m);
    }
    props.par_sort_unstable_by(by);
    let cs: Vec<Vec<u8>> = props.iter().map(|(s, _)| s.to_vec()).collect();
    let ct = Trie::new(&cs);
    let t2 = t0.elapsed().as_secs_f64();
    let b = sweep(text, gain, &Sweep { v, nv, usage, cand: Some((&ct, cs.len())), propose: false, maxlen });
    if std::env::var("RP_TIME").is_ok() {
        log(format!("  timing: propose {t1:.1}s, filter+trie {:.1}s, gains {:.1}s", t2 - t1, t0.elapsed().as_secs_f64() - t2));
    }
    let mut out: Vec<(&'static [u8], u64)> = props.iter().zip(&b.gains).map(|(p, &g)| (p.0, g)).filter(|x| x.1 > 0).collect();
    out.sort_unstable_by(|x, y| y.1.cmp(&x.1).then(x.0.cmp(y.0)));
    (out, b)
}

fn show(s: &[u8]) -> String {
    format!("{:?}", String::from_utf8_lossy(s))
}

// ----------------------------------------------------------------------------------------- grow
fn grow(text_path: &str, outdir: &str, sizes: &[usize]) {
    let (text, chunks) = load_text(text_path);
    let maxlen = envf("RP_L", 64.0) as usize;
    let frac = envf("RP_GROW", 0.1);
    // larger batches once the vocabulary is big: 0.25 costs ~0.2% at 16k and less above (measured)
    let frac_big = envf("RP_GROW_BIG", 0.25);
    let big_at = envf("RP_GROW_BIG_AT", 16384.0) as usize;
    let prop = sample(&chunks, envf("RP_PROP", 0.05), 1);
    let gain = sample(&chunks, envf("RP_GAIN", 0.2), 2);
    log(format!("{} bytes, {} chunks; proposals on {}, gains on {}; L {maxlen}, growth {frac}", text.len(), chunks.len(), prop.len(), gain.len()));
    let mut md = Model { learned: vec![], maxlen };
    let mut sizes = sizes.to_vec();
    sizes.sort_unstable();
    for &target in &sizes {
        while md.rows() < target {
            let cur = md.learned.len();
            let f = if md.rows() >= big_at { frac_big } else { frac };
            let b = ((cur as f64 * f) as usize).max(64).min(target - md.rows());
            let toks = md.tokens();
            let v = Trie::new(&toks);
            let (cands, acc) = candidates(text, &v, toks.len(), &prop, &gain, 3 * b + 1000, maxlen, false);
            if cands.is_empty() {
                log("no candidates with a positive gain".into());
                break;
            }
            let k = b.min(cands.len());
            log(format!(
                "rows {} -> {}: gain-sample {:.4} B/tok; top {}",
                md.rows(),
                md.rows() + k,
                acc.bytes as f64 / acc.cost as f64,
                cands[..5.min(k)].iter().map(|c| format!("{}:{}", show(c.0), c.1)).collect::<Vec<_>>().join(" ")
            ));
            md.learned.extend(cands[..k].iter().map(|c| c.0.to_vec()));
        }
        md.save(&format!("{outdir}/grow_{target}.json"), serde_json::json!({"stage": "grow", "rows": md.rows()}));
        log(format!("snapshot {target}: {} rows", md.rows()));
    }
}

// ----------------------------------------------------------------------------------------- swap
fn swap(text_path: &str, snap: &str, out: &str, rounds: usize) {
    let (text, chunks) = load_text(text_path);
    let mut md = Model::load(snap);
    let maxlen = md.maxlen;
    let prop = sample(&chunks, envf("RP_PROP", 0.05), 1);
    let gain = sample(&chunks, envf("RP_GAIN", 0.2), 2);
    let opt = sample(&chunks, envf("RP_OPT", 1.0), 3);
    let maxcap = ((md.learned.len() as f64 * envf("RP_SWAP", 0.02)) as usize).max(16);
    let mut cap = maxcap;
    let cost_of = |md: &Model| {
        let toks = md.tokens();
        let v = Trie::new(&toks);
        let a = sweep(text, &opt, &Sweep { v: &v, nv: toks.len(), usage: false, cand: None, propose: false, maxlen });
        (a.cost, a.bytes)
    };
    let (mut cost, bytes) = cost_of(&md);
    log(format!("{} rows; optimisation text {} bytes: {:.4} B/tok", md.rows(), bytes, bytes as f64 / cost as f64));
    let mut hist = vec![];
    for r in 0..rounds {
        let toks = md.tokens();
        let v = Trie::new(&toks);
        let (cands, acc) = candidates(text, &v, toks.len(), &prop, &gain, 4 * cap + 1000, maxlen, true);
        // removal loss of each learned token: usage x (tokens it needs without itself - 1)
        let mut loss: Vec<(u64, usize)> = (0..md.learned.len())
            .into_par_iter()
            .map(|k| {
                let t = 256 + k;
                let u = acc.usage[t];
                if u == 0 {
                    return (0, k);
                }
                let s = &toks[t];
                let mut e = vec![0u32; s.len() + 1];
                for i in (0..s.len()).rev() {
                    let mut best = u32::MAX;
                    v.walk(&s[i..], |l, id| {
                        if id as usize != t {
                            best = best.min(e[i + l]);
                        }
                    });
                    e[i] = best + 1;
                }
                (u * (e[0] as u64 - 1), k)
            })
            .collect();
        loss.sort_unstable();
        let mut n = 0;
        while n < cap && n < cands.len() && n < loss.len() && cands[n].1 > loss[n].0 {
            n += 1;
        }
        if n == 0 {
            log(format!("round {r}: no exchange with gain > loss"));
            break;
        }
        let old = md.learned.clone();
        let drop: std::collections::HashSet<usize> = loss[..n].iter().map(|x| x.1).collect();
        let mut nl: Vec<Vec<u8>> = md.learned.iter().enumerate().filter(|(k, _)| !drop.contains(k)).map(|(_, s)| s.clone()).collect();
        nl.extend(cands[..n].iter().map(|c| c.0.to_vec()));
        md.learned = nl;
        let (c2, _) = cost_of(&md);
        let ok = c2 < cost;
        log(format!(
            "round {r}: swap {n} (cap {cap}); est gain {} loss {}; tokens {} -> {} ({:+.3}%) {}; in {} out {}",
            cands[..n].iter().map(|c| c.1).sum::<u64>(),
            loss[..n].iter().map(|x| x.0).sum::<u64>(),
            cost,
            c2,
            100.0 * (c2 as f64 / cost as f64 - 1.0),
            if ok { "accept" } else { "reject" },
            cands[..3.min(n)].iter().map(|c| show(c.0)).collect::<Vec<_>>().join(" "),
            loss[..3.min(n)].iter().map(|x| show(&old[x.1])).collect::<Vec<_>>().join(" ")
        ));
        hist.push(serde_json::json!([r, n, cost, c2, ok]));
        if ok {
            cost = c2;
            cap = (cap * 3 / 2).min(maxcap);
        } else {
            md.learned = old;
            cap /= 2;
            if cap < 16 {
                break;
            }
        }
        md.save(out, serde_json::json!({"stage": "swap", "rows": md.rows(), "rounds": hist, "opt_bpt": bytes as f64 / cost as f64}));
    }
    md.save(out, serde_json::json!({"stage": "swap", "rows": md.rows(), "rounds": hist, "opt_bpt": bytes as f64 / cost as f64}));
    log(format!("done: {:.4} B/tok on the optimisation text", bytes as f64 / cost as f64));
}

// ----------------------------------------------------------------------------------------- eval
fn eval(vocab: &str, val: &str) {
    let md = Model::load(vocab);
    let toks = md.tokens();
    let v = Trie::new(&toks);
    let docs: Vec<String> = serde_json::from_slice(&std::fs::read(val).unwrap()).unwrap();
    let (tok, bytes, bad) = docs
        .par_iter()
        .map(|d| {
            let s = d.as_bytes();
            let mut seg = Seg::new();
            seg.run(&v, s, md.maxlen, false);
            // the path must spell the document
            let mut rebuilt = Vec::with_capacity(s.len());
            for &(_, t) in &seg.path {
                rebuilt.extend_from_slice(&toks[t as usize]);
            }
            (seg.path.len() as u64, s.len() as u64, (rebuilt != s) as u64)
        })
        .reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    let n = docs.len() as u64;
    let out = serde_json::json!({"bytes": bytes, "tokens": tok, "docs": n, "lossless_failures": bad, "base_rows": 257,
        "rows": md.rows(), "bytes_per_token": bytes as f64 / (tok + n) as f64, "bytes_per_token_noeos": bytes as f64 / tok as f64});
    let mut so = std::io::stdout();
    writeln!(so, "{out}").unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("grow") => grow(&a[2], &a[3], &a[4].split(',').map(|s| s.parse().unwrap()).collect::<Vec<_>>()),
        Some("swap") => swap(&a[2], &a[3], &a[4], a[5].parse().unwrap()),
        Some("eval") => eval(&a[2], &a[3]),
        _ => {
            eprintln!("usage: vocab_repair grow TEXT OUTDIR SIZES | swap TEXT SNAP OUT ROUNDS | eval VOCAB VAL");
            std::process::exit(2);
        }
    }
}
