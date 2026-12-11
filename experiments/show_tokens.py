"""Render how tokenizers split a piece of text, as an HTML page (and a PNG with --png).

Super Combinatorial BPE tokens are drawn as one box per token: the prefix (whitespace / punctuation
before the word) on a grey band, the core in a colour by how many words it spans, the suffix on an
amber band; a dot under the core marks a case variation (Capitalised / UPPER / Title). Other
tokenizers are drawn as plain boxes. Token counts and bytes per token are given per panel.

    python experiments/show_tokens.py OUT.html TEXTFILE TOKENIZER.json [TOKENIZER.json ...] [--png OUT.png]
"""
import html
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cbpe.superbpe import SuperCombinatorialBPE, apply_super_variation  # noqa: E402
from cbpe.tokenizers import load  # noqa: E402

WORDS = re.compile(r"[^\W_]+(?:[’'][^\W_]+)?")
CORE_BG = {1: "#ffffff", 2: "#d7e8fb", 3: "#a9cdf5", 4: "#7fb2ee"}


def esc(s):
    return html.escape(s).replace("\n", '<span class="nl">↵</span>')


def pieces_scbpe(t, text):
    out = []
    for v, p, c, s in t.encode(text):
        core = t.vocab[c]
        core = core if isinstance(core, bytes) else apply_super_variation(v, t.stored(c))
        out.append((t.prefixes[p], core, t.suffixes[s], v))
    # merge byte-fallback runs into the characters they spell
    merged = []
    for pre, core, suf, v in out:
        if isinstance(core, bytes) and merged and isinstance(merged[-1][1], bytes) and not merged[-1][2] and not pre:
            merged[-1] = (merged[-1][0], merged[-1][1] + core, suf, v)
        else:
            merged.append((pre, core, suf, v))
    return [(pre, core.decode("utf-8", "replace") if isinstance(core, bytes) else core, suf, v)
            for pre, core, suf, v in merged]


def panel(name, t, text):
    nb = len(text.encode("utf-8"))
    spans = []
    if isinstance(t, SuperCombinatorialBPE):
        toks = pieces_scbpe(t, text)
        n = len(t.encode(text))
        for pre, core, suf, v in toks:
            k = min(4, max(1, len(WORDS.findall(core))))
            dot = '<span class="case"></span>' if v in (1, 2, 4) else ""
            spans.append(f'<span class="tok">' + (f'<span class="pre">{esc(pre)}</span>' if pre else "")
                         + f'<span class="core" style="background:{CORE_BG[k]}">{esc(core)}{dot}</span>'
                         + (f'<span class="suf">{esc(suf)}</span>' if suf else "") + "</span>"
                         + ("<br>" if "\n" in pre + core + suf else ""))
    else:
        ids = t.encode(text)
        n = len(ids)
        buf = b""
        for i in ids:
            if hasattr(t, "bpe"):
                buf += t.bpe.id_bytes(i)
            else:
                piece = t.vocab[i]
                buf += piece if isinstance(piece, bytes) else piece.encode("utf-8")
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            buf = b""
            k = min(4, max(1, len(WORDS.findall(s))))
            spans.append(f'<span class="tok"><span class="core" style="background:{CORE_BG[k]}">{esc(s)}</span></span>'
                         + ("<br>" if "\n" in s else ""))
    return (f'<section><h2>{html.escape(name)} <small>{n} tokens · {nb / n:.2f} bytes/token</small></h2>'
            f'<div class="text">{"".join(spans)}</div></section>')


CSS = """
body{font-family:'DejaVu Sans',Arial,sans-serif;color:#1f1f1c;margin:24px;width:1180px}
h1{font-size:20px;margin:0 0 6px} h2{font-size:15px;margin:18px 0 8px} h2 small{font-weight:normal;color:#55544f}
.legend{font-size:12px;color:#55544f;margin-bottom:6px}
.legend span.sw{display:inline-block;width:14px;height:12px;border:1px solid #b9b8b2;vertical-align:-2px;margin:0 3px 0 10px}
.text{font-size:14px;line-height:2.15}
.tok{display:inline-block;border:1px solid #8c8b85;border-radius:4px;margin:1px 1px;white-space:pre;overflow:hidden;
     vertical-align:middle;line-height:1.45}
.tok > span{padding:0 1px}
.pre{background:#d9d8d3;color:#55544f} .suf{background:#f6cf8e;color:#5a3b00}
.core{position:relative} .nl{color:#8c8b85}
.case{position:absolute;left:50%;bottom:-1px;width:5px;height:5px;margin-left:-2px;border-radius:50%;background:#138a60}
"""


def main():
    args = sys.argv[1:]
    png = None
    if "--png" in args:
        k = args.index("--png")
        png = args[k + 1]
        del args[k:k + 2]
    out, textfile, toks = args[0], args[1], args[2:]
    text = open(textfile, encoding="utf-8").read()
    legend = ('<div class="legend">Box = one token.'
              '<span class="sw" style="background:#d9d8d3"></span>prefix (space / punctuation before the word)'
              '<span class="sw" style="background:#f6cf8e"></span>suffix'
              '<span class="sw" style="background:#ffffff"></span>1 word'
              '<span class="sw" style="background:#d7e8fb"></span>2 words'
              '<span class="sw" style="background:#a9cdf5"></span>3'
              '<span class="sw" style="background:#7fb2ee"></span>4+ words in one token'
              '&nbsp;&nbsp;<span style="color:#138a60">●</span> case variation (Capitalised / UPPER / Title)'
              ' &nbsp; ↵ newline</div>')
    body = "".join(panel(os.path.basename(p).replace(".json", ""), load(p), text) for p in toks)
    page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>" \
           f"<h1>How the text is split into tokens</h1>{legend}{body}</body></html>"
    open(out, "w", encoding="utf-8").write(page)
    if png:
        import subprocess  # Playwright for Node (require("playwright")), as preinstalled in this setup
        js = ("const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();"
              "const p=await b.newPage({viewport:{width:1230,height:800},deviceScaleFactor:2});"
              f"await p.goto('file://{os.path.abspath(out)}');await p.screenshot({{path:'{os.path.abspath(png)}',fullPage:true}});"
              "await b.close();})();")
        subprocess.run(["node", "-e", js], check=True)

if __name__ == "__main__":
    main()
