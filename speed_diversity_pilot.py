"""compare_trading.py's figures for the bot-curriculum pilots (trading off vs on), per algorithm.

compare_trading.py is used unchanged; this wrapper only lets the evaluation table be chosen
(compare_trading reads win rates vs "random" = 3 random bots, which the pilots now also have,
see run_speed_diversity.sh) and skips figures whose inputs a pilot folder does not have.

    python speed_diversity_pilot.py --off results/rq2_pilot_notrade/ppo/simple \\
        --on results/rq2_curriculum_pilot/simple --out results/speed_diversity_pilot/ppo

Main output: <out>/figures/3_tradeoff.png (learning speed = mean win rate vs the bots over the
evaluated checkpoints 0, 50, 100, 150, 199; diversity = mean JS divergence of the last 10 iterations).
"""
from __future__ import annotations

import argparse
import traceback
import warnings
from pathlib import Path

import compare_trading as ct
import plot_rq2


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--off", required=True, help="pilot arm folder with trading off (runs/, eval.csv)")
    ap.add_argument("--on", required=True, help="pilot arm folder with trading on")
    ap.add_argument("--opponent", default="random", help="eval.csv table for the win rates")
    ap.add_argument("--strategies", nargs="+", default=["none", "shared", "interleave"])
    ap.add_argument("--threshold", type=float, default=0.40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ct.STRATS[:] = ["none"] + [s for s in args.strategies if s != "none"]
    out = Path(args.out)
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    data = {}
    for setting, d in (("off", args.off), ("on", args.on)):
        _, conds = plot_rq2.load(Path(d), args.opponent)
        missing = [s for s in ct.STRATS if s not in conds]
        if missing:
            raise SystemExit(f"{d}: no runs for {missing}")
        no_eval = [r["seed"] for s in ct.STRATS for r in conds[s] if not r["eval"]]
        if no_eval:
            raise SystemExit(f"{d}: runs without '{args.opponent}' rows in eval.csv")
        data[setting] = {s: conds[s] for s in ct.STRATS}
        print(f"trading {setting}: {d}: " + ", ".join(f"{s} ({len(conds[s])} seeds)" for s in ct.STRATS))
    data["dirs"] = (args.off, args.on)

    jobs = [("3_tradeoff", lambda: ct.fig_tradeoff(data, figs)),
            ("1_learning_curves", lambda: ct.fig_learning_curves(data, figs, args.threshold)),
            ("2_gain_vs_none", lambda: ct.fig_gain(data, figs)),
            ("4_diversity", lambda: ct.fig_per_iteration(
                data, figs, "js_diversity", "4_diversity.png", "Do the agents stay distinct?",
                "Mean pairwise JS divergence between the 4 policies on the same states (5-iteration mean)",
                "policy diversity (JS divergence)", share_y=True)),
            ("summary.md", lambda: ct.summary_md(data, out, args.threshold))]
    for name, fn in jobs:
        try:
            fn()
            print(f"  wrote {name}")
        except Exception as e:                       # e.g. a field the pilot logs do not have
            print(f"  skipped {name}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=1)


if __name__ == "__main__":
    main()
