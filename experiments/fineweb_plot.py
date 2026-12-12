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
import textwrap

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


MAIN = {"bpe", "superbpe_f0.9", "cbpe", "supercbpe_f0.9"}


def style(name):
    base = name.split("_f")[0]
    lab, col = STYLE[base]
    if "_f" in name and base != "cbpe":
        f = float(name.split("_f")[1].split("_")[0])
        lab += " (casing only, no cross-word)" if f == 1.0 and base == "supercbpe" else f" (t = {f:.0%} of V)"
    if name.endswith("_numban"):
        lab += ", numbers banned"
    return lab, col


def model(V, rinf, c, k, vs, V0):
    return rinf - c * np.power(np.maximum(V - V0 + vs, 1.0), -k)


def plateaus(p, rho):
    """A fit counts as a plateau when the measured curve has reached 97% of its fitted asymptote."""
    return rho.max() >= 0.97 * p["rho_inf"]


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
    # the super methods are drawn with the default stage-2 rules (digits: numbers may join phrases);
    # casing-only and the other rule ablations are not drawn here (see fineweb_rules_plot.py)
    # the earlier runs that banned numbers from phrases are drawn thin for comparison (t = 90% only)
    for m in ("superbpe", "supercbpe"):
        for f in ("0.9", "0.5"):
            if f"{m}_f{f}_digits" in res:
                if f == "0.9" and f"{m}_f{f}" in res:
                    res[f"{m}_f{f}_numban"] = res[f"{m}_f{f}"]
                res[f"{m}_f{f}"] = res[f"{m}_f{f}_digits"]
    res = {k: v for k, v in res.items() if not k.endswith("_f1.0") and "cap2000" not in k
           and (k.count("_") < 2 or k.endswith("_numban"))}
    order = sorted(res, key=lambda n: list(STYLE).index(n.split("_f")[0]) + (0.5 if n.endswith("f1.0") else 0))
    fits, curves = {}, {}
    for name in order:
        pts = sorted((int(V), r[a.metric], r.get("base_rows")) for V, r in res[name].items())
        Vs = np.array([p[0] for p in pts], float)
        rho = np.array([p[1] for p in pts], float)
        V0 = pts[0][2] or 2753
        curves[name] = (Vs, rho)
        if len(Vs) >= 5 and not name.endswith("_numban"):
            fits[name] = fit(Vs, rho, V0)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": INK3,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(14, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.32, wspace=0.2)
    ax, bx, cx = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    main = [n for n in order if n in MAIN]
    vmin = min(c[0].min() for c in curves.values())
    vmax = max(c[0].max() for c in curves.values())
    grid = np.exp(np.linspace(np.log(vmin), np.log(vmax * 2), 300))
    ticks = [v for v in (2 ** k for k in range(10, 22)) if vmin * 0.9 <= v <= vmax * 2.1]

    def xfmt(axis, ts):
        axis.set_xscale("log", base=2)
        axis.xaxis.set_major_locator(FixedLocator(ts))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set_xticklabels([f"{v // 1024}k" if v < 2 ** 20 else f"{v // 2 ** 20}M" for v in ts])
        axis.grid(True, color=GRID, lw=0.8)
        axis.set_axisbelow(True)
        for sp in ("top", "right"):
            axis.spines[sp].set_visible(False)

    for name in [n for n in order if n.endswith("_numban")]:
        lab, col = style(name)
        Vs, rho = curves[name]
        ax.plot(Vs, rho, "o--", color=col, lw=1.2, ms=3.5, mfc="white", alpha=0.75, label=lab, zorder=2)
        ax.annotate(f"{rho[-1]:.2f}", (Vs[-1], rho[-1]), xytext=(-5, -13), textcoords="offset points",
                    ha="right", fontsize=8, color=col, alpha=0.85)
    for name in main:
        lab, col = style(name)
        Vs, rho = curves[name]
        ax.plot(Vs, rho, "o-", color=col, lw=2.2, ms=5.5, label=lab, zorder=3)
        for V, r in zip(Vs, rho):
            last_free = name in fits and not plateaus(fits[name], rho) and V == Vs.max()
            if (V in (65536, 524288) or V == Vs.max()) and not last_free:
                below = name.startswith("superbpe")
                ax.annotate(f"{r:.2f}", (V, r), xytext=(6, -13) if below else (0, 7), textcoords="offset points",
                            ha="left" if below else "center", fontsize=8.5, color=col)
        if name in fits and not plateaus(fits[name], rho):
            # no plateau inside the measured range: the saturating fit's rho_inf is an extrapolation artefact,
            # so report the log-linear slope over the largest sizes instead
            sl = np.polyfit(np.log2(Vs[-4:]), rho[-4:], 1)[0]
            fits[name]["slope_per_doubling_top4"] = float(sl)
            ax.annotate(f"{rho[-1]:.2f}: +{sl:.2f} B/tok per\ndoubling, no plateau yet", (Vs[-1], rho[-1]), xytext=(10, 0),
                        textcoords="offset points", color=col, fontsize=9, va="center")
        elif name in fits:
            p = fits[name]
            ax.plot(grid, model(grid, p["rho_inf"], p["c"], p["kappa"], p["v_s"], p["V0"]), ":", color=col, lw=1.3)
            txt = f"ρ∞ = {p['rho_inf']:.2f}, κ = {p['kappa']:.2f}"
            ax.annotate(txt, (grid[-1], model(grid[-1], p["rho_inf"], p["c"], p["kappa"], p["v_s"], p["V0"])),
                        xytext=(5, 0), textcoords="offset points", color=col, fontsize=9, va="center")
    xfmt(ax, ticks)
    ax.set_xlim(vmin * 0.85, vmax * 2 * 1.9)
    ax.set_xlabel("vocabulary size V (embedding rows incl. EOS, log scale)")
    ax.set_ylabel("bytes per token, held-out FineWeb-Edu")
    ax.set_title("A   Bytes per token vs vocabulary size (dotted: fit ρ∞ − c·(V − V0 + vs)^−κ)", loc="left",
                 fontsize=12, color=INK, fontweight="bold")
    h, l = ax.get_legend_handles_labels()
    k = sorted(range(len(l)), key=lambda i: l[i].endswith("numbers banned"))  # thin comparison lines last
    ax.legend([h[i] for i in k], [l[i] for i in k], frameon=False, loc="upper left", fontsize=10)

    # B: rows needed to match standard BPE's compression
    bVs, brho = curves["bpe"]
    out_ratio = {}
    for name in order:
        if name == "bpe":
            continue
        Vs, rho = curves[name]
        xs, ys = [], []
        for V, r in zip(bVs, brho):
            need = rows_for(r, Vs, rho)
            if need is not None:
                xs.append(V)
                ys.append(V / need)
        out_ratio[name] = dict(zip(map(int, xs), ys))
        if xs and name in MAIN:
            lab, col = style(name)
            bx.plot(xs, ys, "o-", color=col, lw=2, ms=5, label=lab)
            for x, y in zip(xs, ys):
                if x in (65536, xs[-1]):
                    bx.annotate(f"{y:.0f}×" if y >= 10 else f"{y:.1f}×", (x, y), xytext=(0, 7),
                                textcoords="offset points", ha="center", color=col, fontsize=9, fontweight="bold")
    bx.axhline(1, color=INK3, lw=1)
    xfmt(bx, [t for t in ticks if bVs.min() <= t <= bVs.max()])
    bx.set_yscale("log", base=2)
    yt = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    top = max((max(v.values()) for v in out_ratio.values() if v), default=4) * 1.6
    yt = [y for y in yt if y <= top]
    bx.yaxis.set_major_locator(FixedLocator(yt))
    bx.yaxis.set_minor_locator(NullLocator())
    bx.set_yticklabels([f"{y}×" for y in yt])
    bx.set_ylim(0.8, top)
    bx.set_xlabel("standard BPE vocabulary size")
    bx.set_ylabel("× fewer rows for the same bytes per token")
    bx.set_title("B   Rows needed to match standard BPE", loc="left", fontsize=12, color=INK, fontweight="bold")

    # C: gain over standard BPE at the same V, all variants
    bmap = dict(zip(bVs, brho))
    for name in order:
        if name == "bpe":
            continue
        lab, col = style(name)
        Vs, rho = curves[name]
        g = [(V, 100 * (r / bmap[V] - 1)) for V, r in zip(Vs, rho) if V in bmap]
        if not g:
            continue
        ls = "-" if name in MAIN else ("--" if name.endswith("f0.5") else ":")
        cx.plot([x for x, _ in g], [y for _, y in g], "o" + ls, color=col, lw=2 if name in MAIN else 1.6, ms=4.5,
                label=lab, mfc=col if name in MAIN else "white")
    cx.axhline(0, color=INK3, lw=1)
    xfmt(cx, [t for t in ticks if t <= bVs.max()])
    cx.set_xlabel("vocabulary size V")
    cx.set_ylabel("% more bytes per token than standard BPE")
    cx.set_title("C   Gain over standard BPE at the same V", loc="left", fontsize=12, color=INK, fontweight="bold")
    cx.legend(frameon=False, fontsize=8.5, loc="upper left")

    json.dump(fits, open(os.path.join(ROOT, "results", f"fineweb_vocab_{a.tag}_fit.json"), "w"), indent=1)
    docs = next(iter(next(iter(res.values())).values()))
    fig.suptitle("Vocabulary scaling on FineWeb-Edu: BPE, SuperBPE, Combinatorial BPE, Super Combinatorial BPE",
                 x=0.012, ha="left", fontsize=14, fontweight="bold", color=INK, y=0.985)
    fig.text(0.012, 0.008, textwrap.fill(
             f"Trained on the first 2B characters of sample/10BT (all but the last shard); evaluated on the first "
             f"{docs['docs']:,} documents of the last shard ({docs['bytes']:,} bytes) with one EOS token per document. "
             "V counts every embedding row (Combinatorial: variations + prefixes + cores + suffixes) plus EOS. "
             "Super variants learn cross-word merges after t = f·V rows (f = 0.9 unless noted); numbers may join "
             "cross-word phrases unless marked \"numbers banned\". "
             "B interpolates between measured sizes.", 215),
             fontsize=8.5, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.93, bottom=0.115)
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
