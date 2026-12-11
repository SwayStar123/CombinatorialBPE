"""FineWeb-Edu sample/10BT text for the vocabulary-scaling comparison (experiments/fineweb_vocab.py).

Tokenizer training text: the first 2,000,000,000 characters of the training parquet files (all but
the last, in sorted order), documents joined with "\\n\\n". Held-out evaluation: the first 10,000
documents of the last parquet file. Same split as the BPE vocabulary-scaling study this is compared
with.

    python experiments/fineweb_prep.py PARQUET_DIR [--chars 2e9] [--out data/fineweb]
      -> data/fineweb/train.txt, data/fineweb/val.json (list of document strings)
"""
import argparse
import glob
import json
import os

import pyarrow.parquet as pq

VAL_DOCS = 10_000

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet_dir")
    ap.add_argument("--chars", type=float, default=2e9)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "fineweb"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.parquet_dir, "*.parquet")))
    train_files, val_file = files[:-1], files[-1]
    want, have, first = int(a.chars), 0, True
    with open(os.path.join(a.out, "train.txt"), "w", encoding="utf-8", newline="") as f:
        for path in train_files:
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                    s = t if first else "\n\n" + t
                    first = False
                    s = s[:want - have]
                    f.write(s)
                    have += len(s)
                    if have >= want:
                        break
                if have >= want:
                    break
            if have >= want:
                break
    print(f"train: {have:,} chars from {[os.path.basename(p) for p in train_files]}")
    pf = pq.ParquetFile(val_file)
    docs = []
    for rg in range(pf.num_row_groups):
        docs += pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
        if len(docs) >= VAL_DOCS:
            break
    docs = docs[:VAL_DOCS]
    with open(os.path.join(a.out, "val.json"), "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False)
    print(f"val: {len(docs)} docs, {sum(len(d.encode('utf-8')) for d in docs):,} bytes from {os.path.basename(val_file)}")
