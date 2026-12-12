"""RQ2 policy diversity measured with Euclidean distance, trading on vs off.

    python diversity_euclid.py                     # results/rq2_long_{notrade,trading} -> results/rq2_long_euclid
    python diversity_euclid.py --off results/rq2 --on results/rq2_trading --out results/rq2_euclid

Two Euclidean measures, both the mean over the 6 agent pairs (a, b) of one run:

  action_l2   E_s || pi_a(.|s) - pi_b(.|s) ||_2  on a fixed bank of game states.
              Distance between the agents' action-probability vectors (0 = same policy,
              max sqrt(2) = each puts all mass on a different action). This is the functional
              counterpart of the JS divergence logged during training.
  weight_l2   || theta_a - theta_b ||_2 / mean_k ||theta_k||   (all policy weights + biases).
              Distance in parameter space, relative to the weight norm (the param_dist field
              that train_rq2.py logs every iteration). The agents start from independent random
              initialisations, so this starts at ~sqrt(2) and is dominated by the initial
              difference; two different weight vectors can also encode the same policy.

State bank: --states states (with >= 2 legal actions) from games where all four seats play
uniformly random legal moves, seeds from --bank-seed. One bank per setting (trading changes
the observation and action sizes), the same for every run and checkpoint of that setting,
saved to <out>/state_bank_<setting>.npz.

Checkpoints: iter_before_training, every --every iterations and the final one. Values are
cached in <out>/euclid.csv; re-running only computes what is missing.

Figures (<out>/figures):
  1_action_distance.png    action_l2 over training, trading off | on
  2_weight_distance.png    weight_l2 over training (every iteration, from log.jsonl)
  3_final_distance.png     final action_l2 and weight_l2 per strategy, off vs on
  4_speed_vs_distance.png  learning speed (AUC) vs final action_l2
  5_l2_vs_js.png           action_l2 vs JS divergence, every checkpoint (do they agree?)
plus <out>/summary.md.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_trading import SETTINGS, end_labels, finish, handles, run_curve_rows, welch
from plot_rq2 import AXIS, INK2, MUTED, SURFACE, load, mean_ci, smooth, style_of

FIELDS = ["setting", "run", "cond", "seed", "iteration", "action_l2", "weight_l2", "weight_l2_abs", "weight_norm"]


# ------------------------------------------------------------------ state bank
def build_bank(trading: bool, n_states: int, seed: int, per_game: int = 150):
    from catan_env import CatanConfig, CatanCore
    core = CatanCore(CatanConfig(num_players=4, map_type="BASE", vps_to_win=8, trading=trading))
    rng = np.random.default_rng(seed)
    obs, masks, g = [], [], 0
    while len(obs) < n_states:
        game = core.new_game(seed + g)
        states = []
        while not core.is_over(game):
            k = core.current_agent(game)
            m = core.legal_action_mask(game, k)
            legal = np.flatnonzero(m)
            if len(legal) >= 2:
                states.append((core.observation(game, k).astype(np.float32), m))
            core.apply(game, k, int(rng.choice(legal)))
        # spread the states over the whole game (early, mid, late), not just its start
        for i in np.linspace(0, len(states) - 1, min(per_game, len(states))).astype(int):
            obs.append(states[i][0])
            masks.append(states[i][1])
        g += 1
    return np.stack(obs[:n_states]), np.stack(masks[:n_states]), g


def get_bank(out: Path, setting: str, trading: bool, n_states: int, seed: int):
    path = out / f"state_bank_{setting}.npz"
    if path.exists():
        z = np.load(path)
        if len(z["obs"]) == n_states:
            return path
    obs, masks, games = build_bank(trading, n_states, seed)
    np.savez_compressed(path, obs=obs, masks=masks)
    print(f"  state bank ({setting}): {len(obs)} states from {games} random games -> {path}")
    return path


# ------------------------------------------------------------------ distances
def checkpoints(run: Path, every: int):
    its = sorted(int(m.group(1)) for p in run.glob("iter_*.pt") if (m := re.match(r"iter_(\d+)\.pt", p.name)))
    keep = sorted({i for i in its if i % every == 0} | ({its[-1]} if its else set()))
    out = [(-1, run / "iter_before_training.pt")] if (run / "iter_before_training.pt").exists() else []
    return out + [(i, run / f"iter_{i:04d}.pt") for i in keep]


def run_task(task):
    setting, run, bank_path, every, todo = task
    import torch
    torch.set_num_threads(1)
    from catan_env import CatanConfig, CatanCore
    from runeval import load_policy_net
    a = json.loads((Path(run) / "args.json").read_text())
    core = CatanCore(CatanConfig(num_players=4, map_type="BASE", vps_to_win=8, trading=a["trading"]))
    z = np.load(bank_path)
    obs, legal = torch.as_tensor(z["obs"]), torch.as_tensor(z["masks"])
    n = core.n_agents
    pairs = list(itertools.combinations(range(n), 2))
    cond, seed = Path(run).name.rsplit("_s", 1)
    rows = []
    for it, path in checkpoints(Path(run), every):
        if it not in todo:
            continue
        net, _ = load_policy_net(str(path), core)
        with torch.no_grad():
            logits = net(obs.unsqueeze(1).expand(-1, n, -1)).masked_fill(~legal.unsqueeze(1), -1e9)
            p = torch.softmax(logits, -1)                                       # [M, n, A]
            action_l2 = torch.stack([(p[:, i] - p[:, j]).norm(dim=-1).mean() for i, j in pairs]).mean()
            flat = torch.cat([v.reshape(n, -1) for v in net.params.values(True, True)], -1)
            d = torch.stack([(flat[i] - flat[j]).norm() for i, j in pairs]).mean()
            norm = flat.norm(dim=-1).mean()
        rows.append({"setting": setting, "run": Path(run).name, "cond": cond, "seed": int(seed), "iteration": it,
                     "action_l2": float(action_l2), "weight_l2": float(d / norm),
                     "weight_l2_abs": float(d), "weight_norm": float(norm)})
    return rows


def compute(dirs, out: Path, every: int, n_states: int, bank_seed: int, workers: int):
    csv_path = out / "euclid.csv"
    done = set()
    if csv_path.exists():
        done = {(r["setting"], r["run"], int(r["iteration"])) for r in csv.DictReader(open(csv_path))}
    tasks = []
    for setting, rdir in dirs.items():
        bank = get_bank(out, setting, setting == "on", n_states, bank_seed)
        for run in sorted((rdir / "runs").glob("*_s*")):
            if not (run / "args.json").exists():
                continue
            todo = {it for it, _ in checkpoints(run, every)} - {i for s, r, i in done if s == setting and r == run.name}
            if todo:
                tasks.append((setting, str(run), str(bank), every, todo))
    if not tasks:
        return csv_path
    print(f"  {sum(len(t[-1]) for t in tasks)} checkpoints in {len(tasks)} runs to measure")
    os.environ["PYTHONHASHSEED"] = "0"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f, Pool(workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for n, rows in enumerate(pool.imap_unordered(run_task, tasks), 1):
            w.writerows(rows)
            f.flush()
            print(f"  [{n}/{len(tasks)}] {rows[0]['setting']} {rows[0]['run']}: final action_l2 "
                  f"{rows[-1]['action_l2']:.4f}, weight_l2 {rows[-1]['weight_l2']:.3f}")
    return csv_path


# ------------------------------------------------------------------ data
def load_all(dirs, csv_path, strategies):
    euclid = {}
    for r in csv.DictReader(open(csv_path)):
        euclid.setdefault((r["setting"], r["run"]), {})[int(r["iteration"])] = r
    data = {}
    for setting, rdir in dirs.items():
        _, conds = load(rdir, "random")
        for c in strategies:
            for r in conds.get(c, []):
                r["euclid"] = euclid.get((setting, f"{c}_s{r['seed']}"), {})
        data[setting] = {c: conds[c] for c in strategies if c in conds}
    return data


def euclid_rows(runs, key):
    """Aligned x (iteration + 1, 0 = before training) and one row per seed."""
    its = sorted(set.intersection(*[set(r["euclid"]) for r in runs]))
    return np.array(its) + 1, [[float(r["euclid"][i][key]) for i in its] for r in runs]


def final(r, key, window=50):
    """Mean over the checkpoints of the last `window` iterations (450..499 for 500-iteration runs).
    A single checkpoint would depend on where it falls in a blend / interleave cycle: iter 499 is
    right after a blend step, iter 490 nine iterations after one."""
    last = max(r["euclid"])
    return float(np.mean([float(e[key]) for i, e in r["euclid"].items() if i >= last - window]))


def auc(r):
    return float(np.mean(run_curve_rows([r])[1][0]))


# ------------------------------------------------------------------ figures
def panels(data, strategies, ncols=2):
    fig, axes = plt.subplots(1, ncols, figsize=(11, 4.6), sharey=True)
    return fig, axes


def fig_action(data, out, strategies):
    fig, axes = panels(data, strategies)
    for ax, (setting, ls, _) in zip(axes, SETTINGS):
        labels = []
        for c in strategies:
            runs = data[setting].get(c)
            if not runs:
                continue
            col, mk = style_of(c, {})
            x, rows = euclid_rows(runs, "action_l2")
            m, h = mean_ci(rows)
            ax.fill_between(x, m - h, m + h, color=col, alpha=0.12, lw=0)
            ax.plot(x, m, color=col, ls=ls, marker=mk, markersize=4, markevery=5,
                    markeredgecolor=SURFACE, markeredgewidth=1)
            labels.append((x[-1] + 8, m[-1], f"{c} {m[-1]:.3f}"))
        ax.set_title(f"Trading {setting}")
        ax.set_xlabel("training iteration (0 = before training)")
        ax.set_xlim(-5, x[-1] * 1.32)
        ax.set_ylim(bottom=0)
        end_labels(ax, labels, gap_frac=0.045)
    axes[0].set_ylabel("action distance  $\\mathbb{E}\\,\\|\\pi_a - \\pi_b\\|_2$")
    finish(fig, out / "1_action_distance.png", "How different are the agents' policies? (Euclidean, action space)",
           "Mean over agent pairs and over a fixed bank of game states of the Euclidean distance between the "
           "agents' action-probability vectors (0 = identical policies, max √2). Band = 95% CI over 3 seeds; "
           "shared is 0 by construction.", handles(strategies, settings=False))


def fig_weight(data, out, strategies):
    fig, axes = panels(data, strategies)
    for ax, (setting, ls, _) in zip(axes, SETTINGS):
        labels = []
        for c in strategies:
            runs = data[setting].get(c)
            if not runs:
                continue
            col, mk = style_of(c, {})
            n = min(len(r["log"]) for r in runs)
            rows = [[rec["param_dist"] for rec in r["log"][:n]] for r in runs]
            m, h = mean_ci(rows)
            x = np.arange(n) + 1
            ms, hs = smooth(m, 5), smooth(h, 5)
            ax.fill_between(x, ms - hs, ms + hs, color=col, alpha=0.12, lw=0)
            ax.plot(x, ms, color=col, ls=ls, marker=mk, markersize=4, markevery=50,
                    markeredgecolor=SURFACE, markeredgewidth=1)
            labels.append((x[-1] + 8, ms[-1], f"{c} {ms[-1]:.2f}"))
        ax.axhline(np.sqrt(2), color=AXIS, lw=1, zorder=0)
        ax.text(5, np.sqrt(2) - 0.03, "√2: two independent random initialisations", fontsize=8, color=MUTED,
                va="top")
        ax.set_title(f"Trading {setting}")
        ax.set_xlabel("training iteration")
        ax.set_xlim(-5, x[-1] * 1.32)
        ax.set_ylim(bottom=0, top=1.6)
        end_labels(ax, labels, gap_frac=0.045)
    axes[0].set_ylabel("weight distance  $\\|\\theta_a - \\theta_b\\|\\,/\\,\\|\\theta\\|$")
    finish(fig, out / "2_weight_distance.png", "How far apart are the agents' weights? (Euclidean, parameter space)",
           "Mean over agent pairs of the Euclidean distance between the agents' full weight vectors, divided by "
           "the mean weight norm; logged every iteration (5-iteration moving average). The agents start from "
           "independent initialisations (≈√2), so this mostly tracks how much of that initial gap an exchange "
           "strategy closes.", handles(strategies, settings=False))


def fig_final(data, out, strategies):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    keys = [("action_l2", "final action distance  $\\mathbb{E}\\,\\|\\pi_a - \\pi_b\\|_2$"),
            ("weight_l2", "final weight distance  $\\|\\theta_a - \\theta_b\\|\\,/\\,\\|\\theta\\|$")]
    for ax, (key, xlabel) in zip(axes, keys):
        for yi, c in enumerate(strategies):
            col, mk = style_of(c, {})
            for (setting, _, filled), dy in zip(SETTINGS, (-0.17, 0.17)):
                runs = data[setting].get(c)
                if not runs:
                    continue
                vals = [final(r, key) for r in runs]
                m, h = (float(v[0]) for v in mean_ci(np.array(vals)[:, None]))
                ax.scatter(vals, [yi + dy] * len(vals), color=col, marker=mk, s=22, alpha=0.45,
                           facecolors=col if filled else "none", linewidths=1.2, zorder=2)
                ax.errorbar(m, yi + dy, xerr=h, color=col, lw=1.6, capsize=0, zorder=3)
                ax.scatter([m], [yi + dy], color=col, marker=mk, s=70, zorder=4, edgecolors=col if not filled else SURFACE,
                           facecolors=col if filled else SURFACE, linewidths=1.6)
        ax.set_yticks(range(len(strategies)), strategies)
        ax.invert_yaxis()
        ax.set_xlim(left=-0.02 * ax.get_xlim()[1])
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    axes[0].set_title("Action space")
    axes[1].set_title("Parameter space")
    h = [plt.Line2D([], [], color=INK2, marker="o", ls="", markersize=8, markerfacecolor=INK2 if f else SURFACE,
                    markeredgecolor=INK2, label=f"trading {s}") for s, _, f in SETTINGS]
    finish(fig, out / "3_final_distance.png", "Final policy diversity by strategy (Euclidean)",
           "Mean over the checkpoints of the last 50 iterations. Small = one seed, large = mean of 3 seeds with 95% CI. Filled = trading off, "
           "open = trading on.", h)


def fig_tradeoff(data, out, strategies):
    fig, ax = plt.subplots(figsize=(12, 6))
    for setting, _, filled in SETTINGS:
        pts = {}
        for c in strategies:
            runs = data[setting].get(c)
            if not runs:
                continue
            col, mk = style_of(c, {})
            xs, ys = [final(r, "action_l2") for r in runs], [auc(r) for r in runs]
            ax.scatter(xs, ys, color=col, marker=mk, s=24, alpha=0.4, linewidths=1.2,
                       facecolors=col if filled else "none", zorder=2)
            mx, hx = (float(v[0]) for v in mean_ci(np.array(xs)[:, None]))
            my, hy = (float(v[0]) for v in mean_ci(np.array(ys)[:, None]))
            ax.errorbar(mx, my, xerr=hx, yerr=hy, color=col, lw=1.2, alpha=0.8, zorder=3)
            ax.scatter([mx], [my], color=col, marker=mk, s=90, zorder=4, linewidths=1.8,
                       facecolors=col if filled else SURFACE, edgecolors=SURFACE if filled else col)
            ax.annotate(c, (mx, my), xytext=(7, 5), textcoords="offset points", fontsize=8, color=INK2)
            pts[c] = (mx, my)
        if "none" in pts:
            ax.annotate(f"trading {setting}", pts["none"], xytext=(0, -24), textcoords="offset points",
                        ha="center", fontsize=10, fontweight="bold", color="#0b0b0b")
    ax.set_xlabel("final action distance  $\\mathbb{E}\\,\\|\\pi_a - \\pi_b\\|_2$  (0 = identical agents)")
    ax.set_ylabel("learning speed (mean win rate over training)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.text(0.99, 0.98, "fast and distinct", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=MUTED)
    h = handles(strategies, settings=False) + [
        plt.Line2D([], [], color=INK2, marker="o", ls="", markersize=8, markerfacecolor=INK2 if f else SURFACE,
                   markeredgecolor=INK2, label=f"trading {s}") for s, _, f in SETTINGS]
    finish(fig, out / "4_speed_vs_distance.png", "Speed vs diversity (Euclidean action distance)",
           "Small = one run, large = mean of 3 seeds with 95% CI. Filled = trading off, open = trading on.", h)


def fig_l2_vs_js(data, out, strategies):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=False)
    for ax, (setting, _, filled) in zip(axes, SETTINGS):
        allx, ally = [], []
        for c in strategies:
            col, mk = style_of(c, {})
            for r in data[setting].get(c, []):
                js = {rec["iter"]: rec["js_diversity"] for rec in r["log"]}
                pts = [(js[i], float(e["action_l2"])) for i, e in r["euclid"].items() if i in js]
                if pts:
                    x, y = zip(*pts)
                    ax.scatter(x, y, color=col, marker=mk, s=12, alpha=0.5, linewidths=0.8,
                               facecolors=col if filled else "none")
                    allx += x
                    ally += y
        if len(allx) > 2:
            from scipy import stats
            rho = stats.spearmanr(allx, ally).correlation
            ax.text(0.02, 0.97, f"Spearman ρ = {rho:.2f}  ({len(allx)} checkpoints)", transform=ax.transAxes,
                    va="top", fontsize=9, color=INK2)
        ax.set_title(f"Trading {setting}")
        ax.set_xlabel("JS divergence (logged on training batches)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("action distance  $\\mathbb{E}\\,\\|\\pi_a - \\pi_b\\|_2$")
    finish(fig, out / "5_l2_vs_js.png", "Do the Euclidean and JS diversity measures agree?",
           "Every checkpoint of every run (iterations 0, 10, ..., 490). JS is computed on that iteration's training "
           "states, the Euclidean distance on the fixed state bank, so some scatter is expected.",
           handles(strategies, settings=False))


# ------------------------------------------------------------------ summary
def summary(data, out, strategies, args):
    L = ["# RQ2 policy diversity, Euclidean distance", "",
         f"Generated by `diversity_euclid.py` from `{args.off}` (trading off) and `{args.on}` (trading on). "
         f"3 seeds per group; final = mean over the checkpoints of the last 50 iterations; mean ± 95% CI over seeds. Action distance on a bank of "
         f"{args.states} states from random-play games (seed {args.bank_seed}).", "",
         "* `action_l2` = mean over agent pairs and states of ‖π_a(·|s) − π_b(·|s)‖₂ (0 = identical, max √2)",
         "* `weight_l2` = mean over agent pairs of ‖θ_a − θ_b‖ / mean ‖θ‖ (≈ √2 = 1.414 for independent "
         "random initialisations)", "",
         "| trading | strategy | action_l2 | action_l2 kept vs none | weight_l2 | auc |", "|---|---|---|---|---|---|"]
    fmt = lambda v, d: f"{v[0]:.{d}f} ± {v[1]:.{d}f}"
    stat = lambda xs: tuple(float(v[0]) for v in mean_ci(np.array(xs)[:, None]))
    for setting, _, _ in SETTINGS:
        base = data[setting].get("none")
        for c in strategies:
            runs = data[setting].get(c)
            if not runs:
                continue
            a = [final(r, "action_l2") for r in runs]
            kept = f"{np.mean(a) / np.mean([final(r, 'action_l2') for r in base]):.0%}" if base else "-"
            L.append(f"| {setting} | {c} | {fmt(stat(a), 4)} | {kept} | "
                     f"{fmt(stat([final(r, 'weight_l2') for r in runs]), 3)} | {fmt(stat([auc(r) for r in runs]), 3)} |")
    L += ["", "## Difference from none (Welch 95% CI)", "",
          "| strategy | trading | Δ action_l2 | Δ weight_l2 |", "|---|---|---|---|"]
    for c in strategies:
        if c == "none":
            continue
        for setting, _, _ in SETTINGS:
            runs, base = data[setting].get(c), data[setting].get("none")
            if not runs or not base:
                continue
            da = welch([final(r, "action_l2") for r in runs], [final(r, "action_l2") for r in base])
            dw = welch([final(r, "weight_l2") for r in runs], [final(r, "weight_l2") for r in base])
            L.append(f"| {c} | {setting} | {da[0]:+.4f} ± {da[1]:.4f} | {dw[0]:+.3f} ± {dw[1]:.3f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print(f"  wrote {out / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--off", default="results/rq2_long_notrade")
    ap.add_argument("--on", default="results/rq2_long_trading")
    ap.add_argument("--out", default="results/rq2_long_euclid")
    ap.add_argument("--strategies", nargs="+", default=["none", "shared", "blend", "distill", "interleave",
                                                        "interleave_wins", "interleave_c2", "interleave_c10"])
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--states", type=int, default=2000)
    ap.add_argument("--bank-seed", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    dirs = {"off": Path(args.off), "on": Path(args.on)}
    csv_path = compute(dirs, out, args.every, args.states, args.bank_seed, args.workers)
    data = load_all(dirs, csv_path, args.strategies)
    strategies = [c for c in args.strategies if any(c in data[s] for s in data)]
    fig_dir = out / "figures"
    fig_action(data, fig_dir, strategies)
    fig_weight(data, fig_dir, strategies)
    fig_final(data, fig_dir, strategies)
    fig_tradeoff(data, fig_dir, strategies)
    fig_l2_vs_js(data, fig_dir, strategies)
    summary(data, out, strategies, args)


if __name__ == "__main__":
    main()
