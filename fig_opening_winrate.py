"""Opening-spot quality vs win rate, one point per agent, for every RQ2 strategy.

Reads the cached self-play decisions of distill_fine.py (<out>/data/<setting>_<run>.npz) and the
final-checkpoint win rates vs 3 random bots from rq2_eval.py (<runs dir>/eval.csv), and writes
<out>/figures/5_opening_quality_vs_winrate.png.

    python fig_opening_winrate.py --out results/rq2_long_distill_fine_all8
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from distill_fine import run_profiles
from distill_rq2 import finish
from plot_rq2 import INK2, ORDER, style_of


def final_winrates(eval_csv):
    rows = list(csv.DictReader(open(eval_csv)))
    last = max(int(r["iteration"]) for r in rows)
    return {(r["run"], int(r["agent"])): float(r["win_rate"])
            for r in rows if int(r["iteration"]) == last and r["opponent"] == "random"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--off", default="results/rq2_long_notrade")
    ap.add_argument("--on", default="results/rq2_long_trading")
    ap.add_argument("--out", default="results/rq2_long_distill_fine_all8")
    ap.add_argument("--strategies", nargs="+", default=ORDER)
    args = ap.parse_args()
    out = Path(args.out)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, setting in zip(axes, ("off", "on")):
        wr = final_winrates(Path(getattr(args, setting)) / "eval.csv")
        xs_all, ys_all = [], []
        for s in args.strategies:
            col, mk = style_of(s, {})
            xs, ys = [], []
            for path in sorted((out / "data").glob(f"{setting}_{s}_s*.npz")):
                run = path.stem.split("_", 1)[1]
                if run.rsplit("_s", 1)[0] != s:
                    continue
                P, cols = run_profiles(dict(np.load(path)), setting)
                pips = P[:, cols.index(("opening", "pips"))]
                for k, x in enumerate(pips):
                    if (run, k) in wr:
                        xs.append(x)
                        ys.append(wr[(run, k)])
            if not xs:
                continue
            ax.scatter(xs, ys, color=col, marker=mk, s=34, label=s, edgecolor="white", linewidth=0.5, zorder=3)
            if s != "shared":  # shared agents are 4 copies of one network: not independent points
                xs_all += xs
                ys_all += ys
        rho, p = spearmanr(xs_all, ys_all)
        ax.text(0.02, 0.97, f"all agents except shared: Spearman ρ = {rho:.2f} (p = {p:.3g}, n = {len(xs_all)})",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color=INK2)
        print(f"  trading {setting}: rho={rho:.3f} p={p:.3g} n={len(xs_all)}")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.12 * (hi - lo))  # headroom for the correlation label
        ax.set_title(f"Trading {setting}")
        ax.set_xlabel("opening spot quality (expected pips of the chosen spot)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("final win rate vs 3 random bots")
    axes[1].legend(loc="lower right", fontsize=8, ncol=2)
    finish(fig, out / "figures" / "5_opening_quality_vs_winrate.png", "Agents that open on better spots win more",
           "One point per agent (final checkpoint). x = pips of the opening spot the agent prefers, averaged over the "
           "opening decisions of its run's self-play games; y = win rate vs random bots (40 games).")


if __name__ == "__main__":
    main()
