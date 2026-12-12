"""Does play-time search (mcts.py) raise the agents' win rates, and does it change the RQ2
comparison between exchange conditions or between PPO and SAC?

Every agent (4 per run) of each run's final checkpoint plays --games games in the seat
next to the bots of --table (default: 1 value + 2 random bots), once for every search budget
in --sims (0 = the plain sampled policy, no search). The same game seeds (map, turn order)
are used for every budget and every run; the gain from search is the per-run difference to
sims=0 over those games. (Dice sequences diverge once play differs: Catanatron's value bot
draws from the game's dice RNG while it evaluates moves.)

    python mcts_eval.py --roots ppo=results/rq2_curriculum_pilot sac=results/rq2_sac_pilot \\
        --arm simple --conds none shared interleave --sims 0 32 128 --games 20 --workers 8

Writes <out>/games.csv (one row per agent x budget x game), <out>/summary.txt and
<out>/search_gain.png. Re-running skips (run, agent, sims) combinations already in games.csv.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

FIELDS = ["algo", "condition", "run", "checkpoint", "agent", "sims", "depth", "table", "game", "seed",
          "won", "final_vp", "rounds", "truncated", "searches", "search_seconds"]


def task_fn(task):
    """One agent of one checkpoint, one search budget, all games (so the nets load once)."""
    algo, cond, run, ckpt, agent, sims, depth, c_puct, table, games, seed, trading = task
    import torch
    torch.set_num_threads(1)
    from catanatron.state_functions import get_actual_victory_points
    from catan_env import CatanConfig, CatanCore
    from evaluate import BOTS
    from mcts import SearchPlayer, load_agent
    core = CatanCore(CatanConfig(num_players=4, map_type="BASE", vps_to_win=8, trading=trading))
    nets = load_agent(ckpt, core)
    rows = []
    bots = table.split(",")
    for g in range(games):
        game_seed = seed + g
        torch.manual_seed(game_seed)
        seats = list(bots)
        seats.insert(agent, None)
        seats = seats[:4]
        me = SearchPlayer(core.colors[agent], core, nets, seat=agent, sims=sims, depth=depth, c_puct=c_puct,
                          seed=game_seed)
        players = [me if s is None else BOTS[s](c) for s, c in zip(seats, core.colors)]
        game = core.new_game(game_seed, players=players)
        while not core.is_over(game):
            game.play_tick()
            core.skip_forced_rejects(game)
        winner = game.winning_color()
        rows.append({"algo": algo, "condition": cond, "run": run, "checkpoint": ckpt, "agent": agent,
                     "sims": sims, "depth": depth, "table": table, "game": g, "seed": game_seed,
                     "won": int(winner == core.colors[agent]),
                     "final_vp": get_actual_victory_points(game.state, core.colors[agent]),
                     "rounds": game.state.num_turns / 4, "truncated": int(winner is None),
                     "searches": me.searches, "search_seconds": round(me.search_seconds, 3)})
    return rows


def final_checkpoint(run: Path):
    its = sorted(run.glob("iter_[0-9]*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return its[-1] if its else None


def mean_ci(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else float("nan")), float("nan")
    from scipy import stats
    return float(v.mean()), float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def fmt(v, pct=False, d=2):
    m, h = mean_ci(v)
    if not np.isfinite(m):
        return "-"
    k, u, dd = (100, "%", 0) if pct else (1, "", d)
    return f"{m * k:.{dd}f}{u}" if not np.isfinite(h) else f"{m * k:.{dd}f} ± {h * k:.{dd}f}{u}"


def summarise(rows, out: Path, sims_list):
    """Per run: mean over its 4 agents and games; then mean ± 95% CI over seeds (runs).
    The gain from search: per run, (budget) - (no search) on the same game seeds."""
    by = defaultdict(lambda: defaultdict(list))     # (algo, cond, sims) -> run -> [(won, vp, sec/search)]
    for r in rows:
        sec = float(r["search_seconds"]) / int(r["searches"]) if int(r["searches"]) else float("nan")
        by[(r["algo"], r["condition"], int(r["sims"]))][r["run"]].append(
            (int(r["won"]), float(r["final_vp"]), sec, float(r["rounds"])))
    keys = sorted({(a, c) for a, c, _ in by})
    lines = ["mean over a run's evaluated agents and games, then mean ± 95% CI over seeds; "
             "gain = per-run difference to sims=0 on the same game seeds", ""]
    lines.append(f"{'algo':<6}{'condition':<12}{'sims':>6}{'win rate':>14}{'final VP':>14}"
                 f"{'win gain':>14}{'VP gain':>14}{'s / search':>12}{'rounds':>8}{'games':>7}")
    gains = {}
    for a, c in keys:
        base = by.get((a, c, 0), {})
        for s in sims_list:
            runs = by.get((a, c, s), {})
            if not runs:
                continue
            win = [np.mean([x[0] for x in v]) for v in runs.values()]
            vp = [np.mean([x[1] for x in v]) for v in runs.values()]
            sec = [np.nanmean([x[2] for x in v]) if any(np.isfinite(x[2]) for x in v) else np.nan
                   for v in runs.values()]
            rounds = [np.mean([x[3] for x in v]) for v in runs.values()]
            dwin = [np.mean([x[0] for x in v]) - np.mean([x[0] for x in base[run]]) for run, v in runs.items()
                    if run in base and s != 0]
            dvp = [np.mean([x[1] for x in v]) - np.mean([x[1] for x in base[run]]) for run, v in runs.items()
                   if run in base and s != 0]
            gains[(a, c, s)] = (mean_ci(vp), mean_ci(dvp))
            n = sum(len(v) for v in runs.values())
            lines.append(f"{a:<6}{c:<12}{s:>6}{fmt(win, pct=True):>14}{fmt(vp):>14}"
                         f"{(fmt(dwin, pct=True) if dwin else '-'):>14}{(fmt(dvp) if dvp else '-'):>14}"
                         f"{(f'{np.nanmean(sec):.2f}' if np.isfinite(np.nanmean(sec)) else '-'):>12}"
                         f"{np.mean(rounds):>8.1f}{n:>7}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (out / "summary.txt").write_text(text + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b0b0b0", "axes.grid": True, "grid.color": "#e6e6e6"})
    algos = sorted({a for a, _ in keys})
    conds = list(dict.fromkeys(c for _, c in keys))
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # categorical slots 1-4, fixed order
    fig, axes = plt.subplots(1, len(algos), figsize=(4.2 * len(algos), 3.4), sharey=True, squeeze=False)
    for i, a in enumerate(algos):
        ax = axes[0][i]
        for j, c in enumerate(conds):
            pts = [(s, gains[(a, c, s)][0]) for s in sims_list if (a, c, s) in gains]
            if not pts:
                continue
            x = np.arange(len(pts))
            m = np.array([p[1][0] for p in pts])
            h = np.nan_to_num(np.array([p[1][1] for p in pts]))
            ax.errorbar(x + (j - (len(conds) - 1) / 2) * 0.06, m, yerr=h, color=colors[j % 4], lw=2, marker="o",
                        ms=5, capsize=2, label=c)
            ax.set_xticks(x, [str(p[0]) for p in pts])
        ax.set_title(a.upper(), fontsize=10)
        ax.set_xlabel("simulations per decision (0 = no search)")
        if i == 0:
            ax.set_ylabel("final VP of the agent")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Effect of play-time search (mean over seeds, 95% CI)", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=len(conds), frameon=False)
    fig.savefig(out / "search_gain.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", nargs="+", default=["ppo=results/rq2_curriculum_pilot", "sac=results/rq2_sac_pilot"],
                    help="algo=pilot folder pairs")
    ap.add_argument("--arm", default="simple")
    ap.add_argument("--conds", nargs="+", default=["none", "shared", "interleave"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: all seeds found")
    ap.add_argument("--agents", nargs="+", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--sims", nargs="+", type=int, default=[0, 32, 128])
    ap.add_argument("--depth", type=int, default=4, help="own decisions per simulation before the leaf value")
    ap.add_argument("--c-puct", type=float, default=1.0)
    ap.add_argument("--table", default="value,random,random", help="bots around the agent")
    ap.add_argument("--games", type=int, default=20, help="games per agent and budget")
    ap.add_argument("--seed", type=int, default=50_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/mcts_eval")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "games.csv"
    done = set()
    rows = []
    if path.exists() and path.stat().st_size > 0:
        rows = list(csv.DictReader(open(path)))
        done = {(r["algo"], r["run"], int(r["agent"]), int(r["sims"]), int(r["depth"]), r["table"]) for r in rows}

    import json
    tasks = []
    for spec in args.roots:
        algo, root = spec.split("=", 1)
        for cond in args.conds:
            for run in sorted((Path(root) / args.arm / "runs").glob(f"{cond}_s*")):
                seed = int(re.search(r"_s(\d+)$", run.name).group(1))
                if args.seeds is not None and seed not in args.seeds:
                    continue
                ck = final_checkpoint(run)
                if ck is None:
                    continue
                trading = json.loads((run / "args.json").read_text())["trading"]
                for agent in args.agents:
                    for s in args.sims:
                        if (algo, f"{algo}/{run.name}", agent, s, args.depth, args.table) in done:
                            continue
                        tasks.append((algo, cond, f"{algo}/{run.name}", str(ck), agent, s, args.depth, args.c_puct,
                                      args.table, args.games, args.seed, trading))
    # the most expensive budgets first, so the pool ends evenly
    tasks.sort(key=lambda t: -t[5])
    print(f"{len(tasks)} tasks ({args.games} games each) on {args.workers} workers")
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f, Pool(args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        t0 = time.time()
        for i, res in enumerate(pool.imap_unordered(task_fn, tasks), 1):
            w.writerows(res)
            f.flush()
            rows += [{k: str(v) for k, v in r.items()} for r in res]
            r = res[0]
            print(f"  [{i}/{len(tasks)}] {r['run']} agent {r['agent']} sims {r['sims']}: "
                  f"{sum(x['won'] for x in res)}/{len(res)} wins, "
                  f"VP {np.mean([x['final_vp'] for x in res]):.2f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    rows = [r for r in rows if int(r["depth"]) == args.depth and r["table"] == args.table]
    summarise(rows, out, args.sims)


if __name__ == "__main__":
    main()
