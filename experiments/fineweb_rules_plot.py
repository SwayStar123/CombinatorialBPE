"""Stage-2 rule ablation for SuperBPE and Super Combinatorial BPE (t = 0.9 V): how much bytes per
token each rule set costs relative to the unruled tokenizer at the same V.

    cap4,colon        SuperBPE's own limits: at most 4 words per token, no token containing ": "
    whole             cross-word merges only join complete words (no "ing the", "ed a")
    cap4,colon,whole  both
    digits            number pretokens may join cross-word phrases ("in 1912 the")
    whole,digits      complete words only, numbers may join

    python experiments/fineweb_rules_plot.py [--tag full]
writes figures/fineweb_rules.svg/.png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
INK, INK2, INK3, GRID = "#1f1f1c", "#55544f", "#8c8b85", "#e3e2dc"
VARIANTS = [("cap4-colon", "≤ 4 words, no \": \" (SuperBPE paper)", "#2a78d6", "o-"),
            ("whole", "complete words only", "#d4561f", "s-"),
            ("cap4-colon-whole", "all three", "#5b4a9e", "^--"),
            ("digits", "numbers may join phrases", "#1f9e6a", "D-"),
            ("whole-digits", "complete words + numbers join", "#b8860b", "v--")]
METHODS = [("superbpe", "SuperBPE (t = 90% of V)"), ("supercbpe", "Super Combinatorial BPE (t = 90% of V)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    res = json.load(open(os.path.join(ROOT, "results", f"fineweb_vocab_{a.tag}.json")))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": INK3,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    table = {}
    for ax, (m, title) in zip(axes, METHODS):
        base = res[f"{m}_f0.9"]
        labels = []
        for key, lab, col, fmt in VARIANTS:
            r = res.get(f"{m}_f0.9_{key}", {})
            pts = sorted((int(V), 100 * (x["bytes_per_token"] / base[V]["bytes_per_token"] - 1))
                         for V, x in r.items() if V in base)
            table[f"{m}_f0.9_{key}"] = dict(pts)
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], fmt, color=col, lw=2, ms=5, label=lab,
                    mfc=col if fmt[0] != "^" else "white")
            labels.append([pts[-1][1], pts[-1][1], pts[-1][0], col])
        labels.sort()
        for i in range(1, len(labels)):  # push end labels apart so they don't overlap
            labels[i][1] = max(labels[i][1], labels[i - 1][1] + 0.075)
        for y, ly, V, col in labels:
            ax.annotate(f"{y:+.2f}%", (V, ly), xytext=(6, 0), textcoords="offset points", va="center",
                        color=col, fontsize=9)
        ax.axhline(0, color=INK3, lw=1)
        ax.set_xscale("log", base=2)
        ticks = sorted({int(V) for V in base})
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t // 1024}k" if t < 1 << 20 else f"{t >> 20}M" for t in ticks])
        ax.set_xlim(ticks[0] * 0.8, ticks[-1] * 1.9)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
        ax.set_xlabel("vocabulary size V")
    axes[0].set_ylabel("bytes per token vs no rules (%)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9.5)
    fig.suptitle("Stage-2 rules: effect on held-out FineWeb-Edu compression", x=0.012, ha="left", fontsize=14,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(ROOT, "figures", f"fineweb_rules.{ext}"), dpi=160)
    for k, v in table.items():
        print(k, {V: round(y, 2) for V, y in v.items()})


if __name__ == "__main__":
    main()
