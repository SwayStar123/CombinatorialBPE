"""Fit and plot the FineWeb-Edu vocabulary-scaling results of experiments/fineweb_vocab.py.

Fits rho(V) = rho_inf - c * (V - V0 + v_s)^(-kappa) per tokenizer (V0 = rows that are not learned
merges or affixes: 256 bytes + alphabet + variations + EOS; v_s >= 0 fitted), and finds, for every
standard-BPE size, how many rows each tokenizer needs for the same bytes per token.

    python experiments/fineweb_plot.py [--tag full]
    -> figures/fineweb_vocab.svg / .png, results/fineweb_vocab_<tag>_fit.json
"""
import argparse
import json
import os
import sys

import matplotlib
import numpy as np
from scipy.optimize import brentq, curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

INK, INK2, INK3, GRID = "#1f1f1c", "#55544f", "#8c8b85", "#e3e2dc"
STYLE = {  # name prefix -> label, colour
    "bpe": ("Standard BPE", "#8c8b85"),
    "superbpe": ("SuperBPE", "#2a78d6"),
    "cbpe": ("Combinatorial BPE", "#138a60"),
    "supercbpe": ("Super Combinatorial BPE", "#d4561f"),
}


def style(name):
    base = name.split("_f")[0]
    lab, col = STYLE[base]
    if "_f" in name and base != "cbpe":
        f = float(name.split("_f")[1])
        lab += " (casing only)" if f == 1.0 and base == "supercbpe" else f" (t = {f:.0%} of V)"
    return lab, col


def model(V, rinf, c, k, vs, V0):
    return rinf - c * np.power(np.maximum(V - V0 + vs, 1.0), -k)


def fit(Vs, rho, V0):
    f = lambda V, rinf, c, k, vs: model(V, rinf, c, k, vs, V0)  # noqa: E731
    best = None
    for k0 in (0.3, 0.6, 0.9, 1.2):
        for vs0 in (1.0, 1000.0, 5000.0):
            try:
                p, _ = curve_fit(f, Vs, rho, p0=[rho.max() + 0.3, 10.0 * (V0 ** k0), k0, vs0],
                                 bounds=([rho.max(), 0, 0.05, 0.0], [rho.max() * 3, np.inf, 5, 1e6]), maxfev=200000)
            except RuntimeError:
                continue
            err = float(np.sum((f(Vs, *p) - rho) ** 2))
            if best is None or err < best[1]:
                best = (p, err)
    p = best[0]
    return {"rho_inf": p[0], "c": p[1], "kappa": p[2], "v_s": p[3], "V0": V0,
            "rmse": float(np.sqrt(best[1] / len(Vs)))}


def rows_for(target, Vs, rho):
    """rows at which a tokenizer reaches `target` bytes/token, interpolating log V linearly between
    measured sizes; None outside the measured range"""
    if target < rho[0] or target > rho[-1]:
        return None
    lv = np.log(Vs)
    return float(np.exp(brentq(lambda x: np.interp(x, lv, rho) - target, lv[0], lv[-1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--metric", default="bytes_per_token")
    ap.add_argument("--out", default="fineweb_vocab")
    a = ap.parse_args()
    res = json.load(open(os.path.join(ROOT, "results", f"fineweb_vocab_{a.tag}.json")))
    order = sorted(res, key=lambda n: list(STYLE).index(n.split("_f")[0]) + (0.5 if n.endswith("f1.0") else 0))
    fits, curves = {}, {}
    for name in order:
        pts = sorted((int(V), r[a.metric], r.get("base_rows")) for V, r in res[name].items())
        Vs = np.array([p[0] for p in pts], float)
        rho = np.array([p[1] for p in pts], float)
        V0 = pts[0][2] or 2753
        curves[name] = (Vs, rho)
        if len(Vs) >= 5:
            fits[name] = fit(Vs, rho, V0)
    json.dump(fits, open(os.path.join(ROOT, "results", f"fineweb_vocab_{a.tag}_fit.json"), "w"), indent=1)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": INK3,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
    vmin = min(c[0].min() for c in curves.values())
    vmax = max(c[0].max() for c in curves.values())
    grid = np.exp(np.linspace(np.log(vmin), np.log(vmax * 4), 300))
    for name in order:
        lab, col = style(name)
        Vs, rho = curves[name]
        dashed = name.endswith("f1.0")
        ax.plot(Vs, rho, "o" + ("--" if dashed else "-"), color=col, lw=2, ms=5, label=lab, zorder=3,
                mfc="white" if dashed else col)
        if name in fits:
            p = fits[name]
            ax.plot(grid, model(grid, p["rho_inf"], p["c"], p["kappa"], p["v_s"], p["V0"]), ":", color=col, lw=1.2)
            if not dashed:
                ax.annotate(f"ρ∞ = {p['rho_inf']:.2f}", (grid[-1], p["rho_inf"]), xytext=(4, 0),
                            textcoords="offset points", color=col, fontsize=9, va="center")
                ax.axhline(p["rho_inf"], color=col, lw=0.6, alpha=0.35, zorder=1)
    ax.set_xscale("log", base=2)
    ticks = [v for v in (2 ** k for k in range(10, 22)) if vmin * 0.9 <= v <= vmax * 4.1]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{v // 1024}k" if v < 2 ** 20 else f"{v // 2 ** 20}M" for v in ticks])
    ax.set_xlabel("vocabulary size V (embedding rows, incl. EOS; log scale)")
    ax.set_ylabel("bytes per token on held-out FineWeb-Edu (higher = fewer tokens)")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("A   Compression vs vocabulary size (dotted: fitted ρ(V))", loc="left", fontsize=12, color=INK,
                 fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)

    # B: rows needed to match standard BPE's compression
    bVs, brho = curves["bpe"]
    out_ratio = {}
    for name in order:
        if name == "bpe":
            continue
        lab, col = style(name)
        Vs, rho = curves[name]
        xs, ys = [], []
        for V, r in zip(bVs, brho):
            need = rows_for(r, Vs, rho)
            if need is not None:
                xs.append(V)
                ys.append(V / need)
        out_ratio[name] = dict(zip(map(int, xs), ys))
        if xs:
            dashed = name.endswith("f1.0")
            bx.plot(xs, ys, "o" + ("--" if dashed else "-"), color=col, lw=2, ms=5, label=lab,
                    mfc="white" if dashed else col)
            if not dashed:
                bx.annotate(f"{ys[-1]:.0f}×" if ys[-1] >= 10 else f"{ys[-1]:.1f}×", (xs[-1], ys[-1]),
                            xytext=(6, 0), textcoords="offset points", color=col, fontsize=9.5, va="center",
                            fontweight="bold")
    bx.axhline(1, color=INK3, lw=1)
    bx.set_xscale("log", base=2)
    bx.set_yscale("log", base=2)
    bx.xaxis.set_major_locator(FixedLocator([t for t in ticks if t <= bVs.max()]))
    bx.xaxis.set_minor_locator(NullLocator())
    bx.set_xticklabels([f"{v // 1024}k" for v in ticks if v <= bVs.max()])
    yt = [1, 2, 4, 8, 16, 32, 64, 128]
    bx.yaxis.set_major_locator(FixedLocator(yt))
    bx.yaxis.set_minor_locator(NullLocator())
    bx.set_yticklabels([f"{y}×" for y in yt])
    bx.set_ylim(0.8, max(4, max((max(v.values()) for v in out_ratio.values() if v), default=4) * 1.5))
    bx.set_xlabel("standard BPE vocabulary size")
    bx.set_ylabel("× fewer rows for the same bytes per token")
    bx.grid(True, color=GRID, lw=0.8)
    bx.set_axisbelow(True)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.set_title("B   Rows needed to match standard BPE", loc="left", fontsize=12, color=INK, fontweight="bold")
    docs = next(iter(next(iter(res.values())).values()))
    fig.suptitle("Bytes per token vs vocabulary size on FineWeb-Edu (sample/10BT)", x=0.015, ha="left",
                 fontsize=14.5, fontweight="bold", color=INK, y=0.995)
    fig.text(0.015, 0.012, f"Tokenizers trained on the first 2B characters of sample/10BT; evaluated on the first "
             f"{docs['docs']:,} documents of the last shard ({docs['bytes']:,} bytes, one EOS token per document). "
             "Super variants switch to cross-word merges at t = 90% of V. Ratios in B interpolate between measured sizes.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(ROOT, "figures", f"{a.out}.{ext}"), dpi=160)
    json.dump({"fits": fits, "rows_ratio_vs_bpe": out_ratio},
              open(os.path.join(ROOT, "results", f"fineweb_vocab_{a.tag}_fit.json"), "w"), indent=1)
    for n, p in fits.items():
        print(f"{n:22} rho_inf {p['rho_inf']:.3f}  kappa {p['kappa']:.3f}  c {p['c']:.3g}  v_s {p['v_s']:.0f}  "
              f"V0 {p['V0']}  rmse {p['rmse']:.4f}")
    for n, r in out_ratio.items():
        print(n, {k: round(v, 2) for k, v in r.items()})


if __name__ == "__main__":
    main()
