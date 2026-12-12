"""Compare SAC and PPO agents trained on the same RQ2 curriculum pilot.

Reads two pilot folders made by run_rq2_curriculum_pilot.sh (PPO: train_rq2_curriculum.py,
SAC: TRAIN=train_rq2_sac.py) and writes <out>/report.txt, <out>/stats.json and figures.

  1. Strength       final VP and win rate against the bot tables at every evaluated
                    checkpoint (the pilots' eval.csv), by environment steps; start, best
                    checkpoint and final checkpoint.
  2. Training       wall-clock time, and per curriculum stage: win rate against the bots,
                    offers and completed trades per game, policy diversity (log.jsonl).
  3. Game play      a behaviour profile of every agent's final checkpoint on one common
                    table (default: the agent + value + random + random, --profile-games
                    games each, same game seeds for both algorithms): game length, where
                    the VPs come from, what gets built and when, bank and player trading,
                    robber targeting, passivity (ending the turn while a VP build was
                    possible), discards.
  4. Head to head   SAC and PPO agents of the same condition and seed at one table, two
                    seats each (both seatings, --h2h-games games in all): who wins more?

All numbers are means over the 4 agents of a run, then mean +- 95% CI (t) over seeds.
Actions are sampled from the policies, as in rq2_eval.py and profile_policies.py.

    python compare_sac_ppo.py --ppo results/rq2_curriculum_pilot --sac results/rq2_sac_pilot \\
        --arm simple --out results/sac_vs_ppo
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import re
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ALGOS = ("ppo", "sac")
COLORS = {"ppo": "#257de0", "sac": "#f47230", "selfplay": "#8c8c8c"}   # palette slots 1, 2 + neutral
LABELS = {"ppo": "PPO", "sac": "SAC", "selfplay": "self-play PPO (no bots)"}
OPPONENTS = ("value,random,random", "value")


# ------------------------------------------------------------------ helpers
def mean_ci(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), 0
    if len(v) == 1:
        return float(v[0]), float("nan"), 1
    from scipy import stats
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(half), len(v)


def fmt(values, d=2, pct=False):
    m, h, n = mean_ci(values)
    if n == 0:
        return "-"
    k = 100 if pct else 1
    unit = "%" if pct else ""
    dd = 0 if pct else d
    return f"{m * k:.{dd}f}{unit}" if n == 1 or not np.isfinite(h) else f"{m * k:.{dd}f} ± {h * k:.{dd}f}{unit}"


def runs_of(root: Path, arm: str, cond: str):
    return sorted(p for p in (root / arm / "runs").glob(f"{cond}_s*") if p.is_dir())


def final_checkpoint(run: Path):
    its = sorted(run.glob("iter_[0-9]*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return its[-1] if its else None


def seed_of(run: Path) -> int:
    return int(re.search(r"_s(\d+)$", run.name).group(1))


# ------------------------------------------------------------------ 1. strength (eval.csv)
def load_eval(path: Path, conds):
    """(cond, opponent) -> iteration -> run -> {"final_vp": mean over agents, "win_rate": ..., "frames": ...}"""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    if not path.exists():
        return out
    for r in csv.DictReader(open(path)):
        cond = re.sub(r"_s\d+$", "", r["run"])
        if cond not in conds:
            continue
        cell = out[(cond, r["opponent"])][int(r["iteration"])][r["run"]]
        for k in ("final_vp", "win_rate"):
            if r.get(k) not in (None, ""):
                cell[k].append(float(r[k]))
        cell["frames"].append(float(r["frames"]))
    return out


def strength(roots, arm, conds, selfplay_csv):
    data = {a: load_eval(roots[a] / arm / "eval.csv", conds) for a in ALGOS}
    data["selfplay"] = load_eval(selfplay_csv, conds)
    curves, summary = {}, {}
    for key in ("selfplay",) + ALGOS:
        for cond in conds:
            for opp in OPPONENTS:
                by_it = data[key].get((cond, opp), {})
                pts = []
                per_run_series = defaultdict(dict)
                for it in sorted(by_it):
                    runs = by_it[it]
                    frames = np.mean([np.mean(v["frames"]) for v in runs.values()])
                    vp = [np.mean(v["final_vp"]) for v in runs.values() if v["final_vp"]]
                    wr = [np.mean(v["win_rate"]) for v in runs.values() if v["win_rate"]]
                    pts.append({"iteration": it, "frames": float(frames), "vp": mean_ci(vp), "win": mean_ci(wr)})
                    for run, v in runs.items():
                        per_run_series[run][it] = (np.mean(v["final_vp"]), np.mean(v["win_rate"]))
                curves[(key, cond, opp)] = pts
                if not per_run_series:
                    continue
                start = [s[min(s)] for s in per_run_series.values()]
                last = [s[max(s)] for s in per_run_series.values()]
                best = [max(s.values(), key=lambda x: x[0]) for s in per_run_series.values()]
                summary[(key, cond, opp)] = {
                    "start_vp": [x[0] for x in start], "start_win": [x[1] for x in start],
                    "best_vp": [x[0] for x in best], "best_win": [x[1] for x in best],
                    "final_vp": [x[0] for x in last], "final_win": [x[1] for x in last],
                }
    return curves, summary


# ------------------------------------------------------------------ 2. training (log.jsonl)
def training(roots, arm, conds):
    out = {}
    for a in ALGOS:
        for cond in conds:
            per_stage = defaultdict(lambda: defaultdict(list))
            wall = []
            frames = []
            for run in runs_of(roots[a], arm, cond):
                log = run / "log.jsonl"
                if not log.exists():
                    continue
                recs = [json.loads(l) for l in open(log)]
                if not recs:
                    continue
                frames.append(recs[-1]["frames"])
                start, end = run / "iter_before_training.pt", final_checkpoint(run)
                if start.exists() and end is not None:
                    wall.append((end.stat().st_mtime - start.stat().st_mtime) / 60)
                acc = defaultdict(lambda: np.zeros(5))
                for r in recs:
                    learners = 4 - r["n_bots"]
                    games = sum(r["learner_games"]) / learners if learners else 0
                    acc[f"{r['bot']}:{r['n_bots']}"] += [sum(r["learner_wins"]), sum(r["learner_games"]),
                                                         r["offers"], r["trades"], games]
                    per_stage[f"{r['bot']}:{r['n_bots']}"]["js"].append(r["js_diversity"])
                for stage, (w, sg, o, t, g) in acc.items():
                    per_stage[stage]["win"].append(w / sg if sg else float("nan"))
                    per_stage[stage]["offers"].append(o / g if g else float("nan"))
                    per_stage[stage]["trades"].append(t / g if g else float("nan"))
                    per_stage[stage]["games"].append(g)
            out[(a, cond)] = {"wall_minutes": wall, "env_steps": frames, "stages": per_stage}
    return out


# ------------------------------------------------------------------ 3 + 4. games (workers)
_NETS = {}


def _net(path, core):
    from runeval import load_policy_net
    if path not in _NETS:
        _NETS[path] = load_policy_net(path, core)[0]
    return _NETS[path]


def _config(trading):
    from catan_env import CatanConfig
    return CatanConfig(num_players=4, map_type="BASE", vps_to_win=8, trading=trading)


def profile_task(task):
    """One agent of one checkpoint on the common table; returns profile_policies.summarize output."""
    key, path, agent, table, games, seed, trading = task
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed + agent)
    from catan_env import CatanCore
    from evaluate import make_policy
    from profile_policies import play, summarize
    config = _config(trading)
    core = CatanCore(config)
    bots = table.split(",")
    seats = list(bots)
    seats.insert(agent, make_policy(_net(path, core), agent, core.n_agents, deterministic=False))
    seats = seats[:4]
    with contextlib.redirect_stdout(io.StringIO()):
        records, truncated, rounds = play(seats, games, config, seed)
    prof = summarize(records[agent])
    prof["rounds"] = float(np.mean(rounds))
    prof["truncated"] = truncated / games
    return key, agent, prof


def h2h_task(task):
    """SAC and PPO checkpoints of one condition/seed, two seats each; seat k uses network k."""
    cond, seed, sac_path, ppo_path, layout, games, game_seed, trading = task
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(game_seed)
    from catan_env import CatanCore
    from evaluate import make_policy, play_match
    config = _config(trading)
    core = CatanCore(config)
    paths = {"sac": sac_path, "ppo": ppo_path}
    seats = [make_policy(_net(paths[a], core), k, 4, deterministic=False) for k, a in enumerate(layout)]
    res = play_match(seats, games, config, seed=game_seed, labels=list(layout))
    out = {a: {"wins": 0, "seat_games": 0, "vp": 0.0, "trades": 0, "offers": 0} for a in ALGOS}
    for k, a in enumerate(layout):
        out[a]["wins"] += int(res.wins[k])
        out[a]["seat_games"] += games
        out[a]["vp"] += float(res.mean_final_vps[k]) * games
        out[a]["trades"] += res.trade[k]["trades"]
        out[a]["offers"] += res.trade[k]["offers"]
    return cond, seed, out, res.truncated, games


PROFILE_METRICS = [   # (label, function of profile -> number, format)
    ("win rate", lambda p: p["win_rate"], "pct"),
    ("final VP", lambda p: p["final_vp"], 2),
    ("game length (rounds)", lambda p: p["rounds"], 1),
    ("VP from settlements / game", lambda p: p["vp_from_per_game"].get("settlements", 0), 2),
    ("VP from cities / game", lambda p: p["vp_from_per_game"].get("cities", 0), 2),
    ("VP from longest road / game", lambda p: p["vp_from_per_game"].get("longest_road", 0), 2),
    ("roads built / game", lambda p: p["builds_per_game"]["road"], 2),
    ("settlements built / game", lambda p: p["builds_per_game"]["settlement"], 2),
    ("cities built / game", lambda p: p["builds_per_game"]["city"], 2),
    ("road share of builds", lambda p: p["build_share"]["road"], "pct"),
    ("reached a 3rd settlement", lambda p: p["reached_third_settlement"], "pct"),
    ("round of first city", lambda p: p["first_city_round"], 1),
    ("opening pips / game", lambda p: p["opening_pips_per_game"], 1),
    ("bank trades / game", lambda p: p["bank_trades_per_game"], 1),
    ("bank trades at 4:1", lambda p: p["bank_ratio_share"][4], "pct"),
    ("offers made / game", lambda p: p["trade"].get("offers", 0) / p["games"], 1),
    # bots never offer, so on a bot table the agent is never asked: count its own offers' success
    ("own offers that became trades", lambda p: (p["trade"].get("trades", 0) / p["trade"]["offers"])
     if p["trade"].get("offers") else float("nan"), "pct"),
    ("player trades completed / game", lambda p: p["trade"].get("trades", 0) / p["games"], 2),
    ("robber: leader hits / chance", lambda p: (p["robber"].get("steals_from_leader", 0)
                                                / p["robber"]["chance_from_leader"])
     if p["robber"].get("chance_from_leader") else float("nan"), 2),
    ("ended turn with a VP build possible", lambda p: p["end_turn_with_vp_build"], "pct"),
    ("cards discarded / game", lambda p: p["cards_discarded_per_game"], 2),
]
FIG_METRICS = ["final VP", "game length (rounds)", "cities built / game", "road share of builds",
               "bank trades / game", "player trades completed / game", "ended turn with a VP build possible",
               "robber: leader hits / chance"]


# ------------------------------------------------------------------ figures
def figures(out, conds, curves, profile_rows, h2h):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#b0b0b0", "axes.labelcolor": "#333333", "xtick.color": "#555555",
                         "ytick.color": "#555555", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8})

    # 1. learning curves by environment steps
    fig, axes = plt.subplots(len(OPPONENTS), len(conds), figsize=(3.6 * len(conds), 5.6), sharey="row", squeeze=False)
    for r, opp in enumerate(OPPONENTS):
        for c, cond in enumerate(conds):
            ax = axes[r][c]
            for key in ("selfplay",) + ALGOS:
                pts = [p for p in curves.get((key, cond, opp), []) if np.isfinite(p["vp"][0])]
                if not pts:
                    continue
                x = np.array([p["frames"] for p in pts]) / 1e6
                m = np.array([p["vp"][0] for p in pts])
                h = np.nan_to_num(np.array([p["vp"][1] for p in pts]))
                style = dict(color=COLORS[key], lw=2, ls="--" if key == "selfplay" else "-")
                ax.plot(x, m, marker="o", ms=4, label=LABELS[key], **style)
                ax.fill_between(x, m - h, m + h, color=COLORS[key], alpha=0.15, lw=0)
            ax.set_title(f"{cond}", fontsize=10)
            if c == 0:
                ax.set_ylabel(f"final VP vs {opp}")
            if r == len(OPPONENTS) - 1:
                ax.set_xlabel("environment steps (millions)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.suptitle("Strength against bots during training (mean of seeds, band = 95% CI)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.savefig(out / "1_strength_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. game-play profile, small multiples
    if profile_rows:
        n = len(FIG_METRICS)
        cols = 4
        fig, axes = plt.subplots((n + cols - 1) // cols, cols, figsize=(3.4 * cols, 2.8 * ((n + cols - 1) // cols)),
                                 squeeze=False)
        x = np.arange(len(conds))
        w = 0.36
        for i, metric in enumerate(FIG_METRICS):
            ax = axes[i // cols][i % cols]
            for j, a in enumerate(ALGOS):
                stats = [mean_ci(profile_rows.get((a, cond), {}).get(metric, [])) for cond in conds]
                m = np.array([s[0] for s in stats])
                h = np.nan_to_num(np.array([s[1] for s in stats]))
                ax.bar(x + (j - 0.5) * w, m, w * 0.92, color=COLORS[a], label=LABELS[a],
                       yerr=h, error_kw=dict(ecolor="#444444", lw=1, capsize=2))
            ax.set_xticks(x, conds)
            ax.set_title(metric, fontsize=9)
            ax.grid(axis="x", visible=False)
        for k in range(n, axes.size):
            axes.flat[k].axis("off")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.suptitle("Game play of the final checkpoints on the common table (whiskers = 95% CI over seeds)",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
        fig.savefig(out / "2_gameplay_profile.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 3. head to head
    if h2h:
        fig, ax = plt.subplots(figsize=(1.6 + 1.4 * len(conds), 3.2))
        x = np.arange(len(conds))
        for j, a in enumerate(ALGOS):
            stats = [mean_ci(h2h.get(cond, {}).get(a, {}).get("win_share", [])) for cond in conds]
            m = np.array([s[0] for s in stats])
            h = np.nan_to_num(np.array([s[1] for s in stats]))
            ax.bar(x + (j - 0.5) * 0.36, m * 100, 0.33, color=COLORS[a], label=LABELS[a], yerr=h * 100,
                   error_kw=dict(ecolor="#444444", lw=1, capsize=2))
        ax.axhline(50, color="#8c8c8c", lw=1, ls="--")
        ax.text(len(conds) - 0.5, 51, "even", color="#555555", ha="right", va="bottom", fontsize=8)
        ax.set_xticks(x, conds)
        ax.set_ylabel("share of decided games won (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False, loc="upper left", ncol=2)
        ax.set_title("SAC vs PPO at the same table (2 seats each)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "3_head_to_head.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ppo", default="results/rq2_curriculum_pilot")
    ap.add_argument("--sac", default="results/rq2_sac_pilot")
    ap.add_argument("--arm", default="simple", help="reward setting folder in both pilots")
    ap.add_argument("--conds", nargs="+", default=["none", "shared", "interleave"])
    ap.add_argument("--selfplay-csv", default=None, help="default: <ppo>/selfplay/eval.csv")
    ap.add_argument("--table", default="value,random,random", help="bots around the agent for the game-play profile")
    ap.add_argument("--profile-games", type=int, default=50, help="games per agent for the profile")
    ap.add_argument("--h2h-games", type=int, default=100, help="head-to-head games per condition and seed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-games", action="store_true", help="only sections 1-2 (no new games)")
    ap.add_argument("--out", default="results/sac_vs_ppo")
    args = ap.parse_args()

    roots = {"ppo": Path(args.ppo), "sac": Path(args.sac)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    selfplay_csv = Path(args.selfplay_csv) if args.selfplay_csv else roots["ppo"] / "selfplay" / "eval.csv"
    conds = args.conds
    lines = []
    say = lambda s="": (print(s), lines.append(s))   # noqa: E731

    # ---- 1
    curves, summ = strength(roots, args.arm, conds, selfplay_csv)
    say(f"SAC vs PPO   ppo={roots['ppo']}  sac={roots['sac']}  arm={args.arm}")
    say("mean over the 4 agents of a run, then mean ± 95% CI over seeds; actions sampled")
    for opp in OPPONENTS:
        say(f"\n1. STRENGTH vs {opp}: final VP / win rate  (best = best evaluated checkpoint of each run)")
        say(f"{'condition':<12}{'algo':<10}{'start VP':>15}{'best VP':>15}{'final VP':>15}"
            f"{'start win':>12}{'best win':>12}{'final win':>12}")
        for cond in conds:
            for key in ("selfplay",) + ALGOS:
                s = summ.get((key, cond, opp))
                if not s:
                    continue
                say(f"{cond:<12}{key:<10}{fmt(s['start_vp']):>15}{fmt(s['best_vp']):>15}{fmt(s['final_vp']):>15}"
                    f"{fmt(s['start_win'], pct=True):>12}{fmt(s['best_win'], pct=True):>12}"
                    f"{fmt(s['final_win'], pct=True):>12}")
        say(f"\n   VP vs {opp} at each checkpoint (environment steps in millions)")
        for cond in conds:
            for a in ALGOS:
                pts = curves.get((a, cond, opp), [])
                if pts:
                    say(f"   {cond:<11}{a:<5}" + "  ".join(f"{p['frames'] / 1e6:.1f}M:{p['vp'][0]:.2f}" for p in pts))

    # ---- 2
    tr = training(roots, args.arm, conds)
    say("\n2. TRAINING")
    say(f"{'condition':<12}{'algo':<6}{'wall-clock (min)':>18}{'env steps (M)':>15}")
    for cond in conds:
        for a in ALGOS:
            t = tr[(a, cond)]
            say(f"{cond:<12}{a:<6}{fmt(t['wall_minutes'], 0):>18}{fmt(np.array(t['env_steps']) / 1e6, 2):>15}")
    say("   (wall-clock from checkpoint file times; PPO and SAC pilots ran with different numbers of parallel jobs)")
    say(f"\n{'condition':<12}{'algo':<6}{'stage':<10}{'win vs bots':>14}{'offers/game':>14}{'trades/game':>14}"
        f"{'js_div':>9}{'games':>8}")
    for cond in conds:
        for a in ALGOS:
            for stage, d in tr[(a, cond)]["stages"].items():
                say(f"{cond:<12}{a:<6}{stage:<10}{fmt(d['win'], pct=True):>14}{fmt(d['offers'], 1):>14}"
                    f"{fmt(d['trades'], 1):>14}{np.nanmean(d['js']):>9.4f}{np.sum(d['games']):>8.0f}")

    # ---- 3 + 4
    profile_rows, h2h = {}, {}
    if not args.skip_games:
        trading = {}
        tasks, pairs = [], []
        for a in ALGOS:
            for cond in conds:
                for run in runs_of(roots[a], args.arm, cond):
                    ck = final_checkpoint(run)
                    if ck is None:
                        continue
                    trading[str(ck)] = json.loads((run / "args.json").read_text())["trading"]
                    for agent in range(4):
                        tasks.append(((a, cond, run.name), str(ck), agent, args.table, args.profile_games,
                                      args.seed + 10_000, trading[str(ck)]))
        for cond in conds:
            sac_runs = {seed_of(r): r for r in runs_of(roots["sac"], args.arm, cond)}
            for run in runs_of(roots["ppo"], args.arm, cond):
                s = seed_of(run)
                if s not in sac_runs:
                    continue
                sp, pp = final_checkpoint(sac_runs[s]), final_checkpoint(run)
                if sp is None or pp is None:
                    continue
                for li, layout in enumerate((("sac", "ppo", "sac", "ppo"), ("ppo", "sac", "ppo", "sac"))):
                    pairs.append((cond, s, str(sp), str(pp), layout, args.h2h_games // 2,
                                  args.seed + 20_000 + 1000 * s + 500 * li, trading.get(str(sp), True)))
        print(f"\nplaying {len(tasks)} profile tasks x {args.profile_games} games and "
              f"{len(pairs)} head-to-head tasks x {args.h2h_games // 2} games on {args.workers} workers ...")
        with Pool(args.workers) as pool:
            per_run = defaultdict(list)
            for key, agent, prof in pool.imap_unordered(profile_task, tasks):
                per_run[key].append(prof)
            h2h_raw = list(pool.imap_unordered(h2h_task, pairs))

        # profiles: per run mean over agents, then per (algo, cond) a list over seeds
        for (a, cond, run), profs in per_run.items():
            row = profile_rows.setdefault((a, cond), defaultdict(list))
            for label, f, _ in PROFILE_METRICS:
                vals = [f(p) for p in profs]
                vals = [v for v in vals if v is not None and np.isfinite(v)]
                row[label].append(float(np.mean(vals)) if vals else float("nan"))
        say(f"\n3. GAME PLAY of the final checkpoints: each agent with {args.table} "
            f"({args.profile_games} games per agent, same game seeds for both algorithms)")
        say(f"{'':<38}" + "".join(f"{cond + ' ' + a:>17}" for cond in conds for a in ALGOS))
        for label, _, kind in PROFILE_METRICS:
            cells = []
            for cond in conds:
                for a in ALGOS:
                    vals = profile_rows.get((a, cond), {}).get(label, [])
                    cells.append(fmt(vals, pct=True) if kind == "pct" else fmt(vals, kind))
            say(f"{label:<38}" + "".join(f"{c:>17}" for c in cells))

        # head to head: per seed, combine both seatings
        per = defaultdict(lambda: defaultdict(lambda: {a: defaultdict(float) for a in ALGOS}))
        trunc = defaultdict(int)
        for cond, s, res, truncated, games in h2h_raw:
            trunc[cond] += truncated
            for a in ALGOS:
                for k, v in res[a].items():
                    per[cond][s][a][k] += v
        say(f"\n4. HEAD TO HEAD: SAC and PPO agents of the same condition and seed, 2 seats each, "
            f"{args.h2h_games} games per seed (both seatings)")
        say(f"{'condition':<12}{'algo':<6}{'share of wins':>16}{'final VP':>14}{'trades/seat-game':>18}")
        for cond in conds:
            h2h[cond] = {}
            for a in ALGOS:
                share, vp, trd = [], [], []
                for s, d in per[cond].items():
                    decided = d["sac"]["wins"] + d["ppo"]["wins"]
                    share.append(d[a]["wins"] / decided if decided else float("nan"))
                    vp.append(d[a]["vp"] / d[a]["seat_games"])
                    trd.append(d[a]["trades"] / d[a]["seat_games"])
                h2h[cond][a] = {"win_share": share, "vp": vp, "trades": trd}
                say(f"{cond:<12}{a:<6}{fmt(share, pct=True):>16}{fmt(vp):>14}{fmt(trd):>18}")
            say(f"{'':<12}games that hit the turn limit: {trunc[cond]}")

    figures(out, conds, curves, profile_rows, h2h)
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    (out / "stats.json").write_text(json.dumps({
        "strength": {"|".join(k): v for k, v in summ.items()},
        "profile": {f"{a}|{c}": dict(v) for (a, c), v in profile_rows.items()},
        "head_to_head": h2h,
    }, indent=1, default=float))
    print(f"\nwrote {out / 'report.txt'}, {out / 'stats.json'} and figures in {out}")


if __name__ == "__main__":
    main()
