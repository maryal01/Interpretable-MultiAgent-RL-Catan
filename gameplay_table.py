"""The game-play comparison table ("Impact of reward shaping on emergent gameplay"), extended
with new columns: RQ2 curriculum agents (PPO, SAC) and the same agents with play-time MCTS.

Every column is a self-play profile in the same format as profile_policies.py: the 4 agents of
a checkpoint at one table (seat k = network k), actions sampled, games seeded 0, 1, 2, ...
Metrics are means over the 4 agents (as in distill_results/compare_v1_trade_notrade.md).
Columns made from several runs (seeds) average the runs; table_ci.md gives ± 95% CI over runs.

Column sources (--col "label|source", repeatable; the defaults reproduce the original table
from its saved profiles and add the 'none' condition of the RQ2 pilots):
  profile:<file.json>   a saved profile_policies.py --json output (the original columns)
  runs:<glob>           the final checkpoint of every finished run folder matching the glob
  runs:<glob>#N         iter_N.pt of every run folder matching the glob
  ckpt:<file.pt>        one checkpoint
  ...@N                 play every seat with MCTS, N simulations per decision (mcts.py)

Extra rows, "vs bots": each agent of each checkpoint in one seat against 1 value + 2 random
bots (--bot-games games per agent; --search-bot-games when searching), the strength the
self-play rows cannot show (self-play win rate is 25% by construction).

    python gameplay_table.py --workers 4              # UT / 199 / 500 iterations, each + MCTS16
    python gameplay_table.py --rq2 none shared interleave   # RQ2 pilot columns, one table per condition

Writes <out>/table.md (+ _ci.md, .csv), or table_<condition>.md with --rq2; profiles and games are cached in <out>/cache,
so re-running (e.g. after the SAC pilot finishes) only plays what is new.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import hashlib
import io
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ORIGINAL_COLS = [
    "Potential-based (490)|profile:distill_results/profile_v1_iter0490.json",
    "No-trade (UT)|profile:distill_results/notrade_iter_before_training.profile.json",
    "No-trade (199)|profile:distill_results/notrade_iter_0199.profile.json",
    "Trade (UT)|profile:distill_results/trade_iter_before_training.profile.json",
    "Trade (199)|profile:distill_results/trade_iter_0199.profile.json",
]
TABLE_COLS = [   # the default table: each column is followed by the same checkpoint(s) with MCTS
    "No-trade (UT)|profile:distill_results/notrade_iter_before_training.profile.json",
    "No-trade (199)|profile:distill_results/notrade_iter_0199.profile.json",
    # 500 iterations: the RQ2 long runs with independent networks (exchange none), as checkpoints_simple*
    "No-trade (500)|runs:results/rq2_long_notrade/runs/none_s*",
    "Trade (UT)|profile:distill_results/trade_iter_before_training.profile.json",
    "Trade (199)|profile:distill_results/trade_iter_0199.profile.json",
    "Trade (500)|runs:results/rq2_long_trading/runs/none_s*",
    # SAC, same setup (self-play, independent networks, simple reward, 6000 frames / iteration)
    "SAC No-trade (199)|runs:results/sac_selfplay/notrade/runs/none_s*#199",
    "SAC No-trade (500)|runs:results/sac_selfplay/notrade/runs/none_s*",
    "SAC Trade (199)|runs:results/sac_selfplay/trade/runs/none_s*#199",
    "SAC Trade (500)|runs:results/sac_selfplay/trade/runs/none_s*",
    # SAC trained against the bot curriculum (RQ2 pilot, trading, 200 iterations)
    "SAC Trade, bot curriculum (200)|runs:results/rq2_sac_pilot/simple/runs/none_s*",
]
CONDITION_COLS = [   # {c} = exchange condition; one table per condition
    "RQ2 PPO {c}|runs:results/rq2_curriculum_pilot/simple/runs/{c}_s*",
    "RQ2 PPO {c} + MCTS16|runs:results/rq2_curriculum_pilot/simple/runs/{c}_s*@16",
    "RQ2 SAC {c}|runs:results/rq2_sac_pilot/simple/runs/{c}_s*",
    "RQ2 SAC {c} + MCTS16|runs:results/rq2_sac_pilot/simple/runs/{c}_s*@16",
]
BOT_TABLE = "value,random,random"


def _share(a, b):
    return a / b if b else float("nan")


ROWS = [  # (section, label, function of one agent's profile + game info, format)
    ("Outcome", "Game length (rounds) ↓", lambda p, g: g["rounds"], 1),
    ("Outcome", "Final VP ↑", lambda p, g: p["final_vp"], 2),
    ("Opening", "Opening pips ↑", lambda p, g: p["opening_pips_per_game"], 1),
    ("Opening", "Ore + wheat share", lambda p, g: p["opening_pip_share"]["ORE"] + p["opening_pip_share"]["WHEAT"], "%"),
    ("Building", "Roads", lambda p, g: p["builds_per_game"]["road"], 2),
    ("Building", "Settlements", lambda p, g: p["builds_per_game"]["settlement"], 2),
    ("Building", "Cities", lambda p, g: p["builds_per_game"]["city"], 2),
    ("Building", "City share of VP", lambda p, g: p["city_share_of_vp_builds"], "%"),
    ("Tempo", "3rd settlement (round) ↓", lambda p, g: p["third_settlement_round"], 1),
    ("Tempo", "Reached (rate)", lambda p, g: p["reached_third_settlement"], "%"),
    ("Tempo", "1st city (round) ↓", lambda p, g: p["first_city_round"], 1),
    ("Resources", "Bank trades", lambda p, g: p["bank_trades_per_game"], 1),
    ("Resources", "Cards discarded / game", lambda p, g: p["cards_discarded_per_game"], 1),
    ("Player trades", "Offers / agent", lambda p, g: p["trade"].get("offers", 0) / p["games"] if g["trading"] else None, 1),
    ("Player trades", "Completed / agent", lambda p, g: p["trade"].get("trades", 0) / p["games"] if g["trading"] else None, 1),
    ("Player trades", "Accept rate", lambda p, g: _share(p["trade"].get("accepts", 0), p["trade"].get("accepts", 0)
                                                         + p["trade"].get("rejects", 0)) if g["trading"] else None, "%"),
    ("Player trades", "Share with leader", lambda p, g: _share(p["trade"].get("trades_with_leader", 0),
                                                               p["trade"].get("trades", 0)) if g["trading"] else None, "%"),
]
BOT_ROWS = [("vs bots (1 value + 2 random)", "Win rate vs bots ↑", "won", "%"),
            ("vs bots (1 value + 2 random)", "Final VP vs bots ↑", "final_vp", 2)]


# ------------------------------------------------------------------ workers
_NETS = {}


def _setup(ckpt):
    import torch
    torch.set_num_threads(1)
    from catan_env import CatanCore
    from profile_policies import config_for_checkpoint
    from mcts import load_agent
    if ckpt not in _NETS:
        config = config_for_checkpoint(ckpt)
        core = CatanCore(config)
        _NETS[ckpt] = (config, core, load_agent(ckpt, core))
    return _NETS[ckpt]


def _player(core, nets, k, sims, seed):
    from evaluate import PolicyPlayer, make_policy
    from mcts import SearchPlayer
    if sims == 0:   # exactly as profile_policies.py: torch-sampled policy
        return PolicyPlayer(core.colors[k], core, make_policy(nets.policy, k, core.n_agents, deterministic=False))
    return SearchPlayer(core.colors[k], core, nets, seat=k, sims=sims, depth=4, seed=seed)


def selfplay_task(task):
    """Games [start, start+n) of a self-play profile; per-seat records as profile_policies.play."""
    ckpt, sims, start, n = task
    import torch
    from catan_env import RobberStats, TradeStats
    from profile_policies import ProfileStats
    config, core, nets = _setup(ckpt)
    records = [[] for _ in range(4)]
    rounds, truncated = [], 0
    for g in range(start, start + n):
        torch.manual_seed(g)
        players = [_player(core, nets, k, sims, seed=1000 * g + k) for k in range(4)]
        game = core.new_game(g, players=players)
        prof, robber, trade = ProfileStats(), RobberStats(), TradeStats()
        for obs in (prof, robber, trade):
            game.watch(obs)
        while not core.is_over(game):
            game.play_tick()
            core.skip_forced_rejects(game)
        truncated += game.winning_color() is None
        rounds.append(game.state.num_turns / core.n_agents)
        per_color = prof.finish(game)
        rob, trd = robber.summary(), trade.summary()
        for i, color in enumerate(core.colors):
            rec = per_color[color]
            rec["robber"] = rob.get(color.value, dict.fromkeys(RobberStats.FIELDS, 0))
            rec["trade"] = trd.get(color.value, dict.fromkeys(TradeStats.FIELDS, 0))
            records[i].append(rec)
    return task, records, rounds, truncated, config.trading


def bots_task(task):
    """Agent k of a checkpoint against BOT_TABLE, games [start, start+n)."""
    ckpt, sims, agent, start, n = task
    import torch
    from catanatron.state_functions import get_actual_victory_points
    from evaluate import BOTS
    config, core, nets = _setup(ckpt)
    out = []
    for g in range(start, start + n):
        seed = 50_000 + g
        torch.manual_seed(seed)
        seats = BOT_TABLE.split(",")
        seats.insert(agent, None)
        players = [_player(core, nets, agent, sims, seed) if s is None else BOTS[s](c)
                   for s, c in zip(seats[:4], core.colors)]
        game = core.new_game(seed, players=players)
        while not core.is_over(game):
            game.play_tick()
            core.skip_forced_rejects(game)
        out.append({"won": int(game.winning_color() == core.colors[agent]),
                    "final_vp": get_actual_victory_points(game.state, core.colors[agent])})
    return task, out


# ------------------------------------------------------------------ columns
def final_checkpoint(run: Path):
    """The run's last checkpoint, only if training finished (iter_<iters-1>.pt exists)."""
    try:
        iters = json.loads((run / "args.json").read_text())["iters"]
    except (OSError, KeyError, ValueError):
        return None
    last = run / f"iter_{iters - 1:04d}.pt"
    return str(last) if last.exists() else None


def parse_col(spec):
    label, source = spec.split("|", 1)
    sims = 0
    if "@" in source:
        source, s = source.rsplit("@", 1)
        sims = int(s)
    iteration = None
    if "#" in source:                           # runs:<glob>#N  -> iter_N.pt of each run
        source, it = source.rsplit("#", 1)
        iteration = int(it)
    kind, arg = source.split(":", 1)
    if kind == "profile" and sims > 0:          # search on the checkpoint the profile was made from
        kind, arg = "ckpt", json.load(open(arg))["checkpoint"]
    if kind == "profile":
        prof = json.load(open(arg))
        return {"label": label, "kind": kind, "profiles": [prof], "ckpts": [prof["checkpoint"]], "sims": sims}
    if kind == "runs":
        runs = [Path(r) for r in sorted(glob.glob(arg)) if Path(r).is_dir()]
        if iteration is None:
            ckpts = [c for c in map(final_checkpoint, runs) if c]
        else:
            ckpts = [str(r / f"iter_{iteration:04d}.pt") for r in runs if (r / f"iter_{iteration:04d}.pt").exists()]
    elif kind == "ckpt":
        ckpts = [arg]
    else:
        raise SystemExit(f"unknown column source {source!r}")
    return {"label": label, "kind": kind, "profiles": None, "ckpts": ckpts, "sims": sims}


def cache_path(cache: Path, *key):
    h = hashlib.sha1(json.dumps(key).encode()).hexdigest()[:12]
    return cache / f"{h}.json"


def run_games(cols, args, cache: Path):
    """Fill cols[i]['profiles'] (self-play) and cols[i]['bots'] (per checkpoint: list of games)."""
    from profile_policies import summarize
    sp_tasks, bot_tasks, wanted = [], [], {}
    for col in cols:
        sims = col["sims"]
        sp_games = args.games if sims == 0 else args.search_games
        b_games = args.bot_games if sims == 0 else args.search_bot_games
        for ck in col["ckpts"]:
            if col["kind"] != "profile":
                p = cache_path(cache, "selfplay", ck, sims, sp_games)
                wanted[("sp", ck, sims)] = p
                if not p.exists():
                    sp_tasks += [(ck, sims, s, min(args.chunk, sp_games - s)) for s in range(0, sp_games, args.chunk)]
            if b_games > 0 and Path(ck).exists():
                p = cache_path(cache, "bots", ck, sims, b_games)
                wanted[("bots", ck, sims)] = p
                if not p.exists():
                    bot_tasks += [(ck, sims, k, s, min(args.chunk, b_games - s))
                                  for k in range(4) for s in range(0, b_games, args.chunk)]
    sp_tasks, bot_tasks = list(dict.fromkeys(sp_tasks)), list(dict.fromkeys(bot_tasks))
    if sp_tasks or bot_tasks:
        print(f"playing {len(sp_tasks)} self-play chunks and {len(bot_tasks)} vs-bot chunks "
              f"(up to {args.chunk} games each) on {args.workers} workers ...", flush=True)
        sp_parts, bot_parts = {}, {}
        tasks = [("sp", t) for t in sp_tasks] + [("bots", t) for t in bot_tasks]
        tasks.sort(key=lambda t: -t[1][1])                     # searching chunks first
        with Pool(args.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_dispatch, tasks), 1):
                kind, payload = res
                if kind == "sp":
                    (ck, sims, start, n), records, rounds, truncated, trading = payload
                    sp_parts.setdefault((ck, sims), []).append((start, records, rounds, truncated, trading))
                else:
                    (ck, sims, k, start, n), games = payload
                    bot_parts.setdefault((ck, sims), []).append((k, start, games))
                print(f"  [{i}/{len(tasks)}] {kind} {payload[0][0]} sims {payload[0][1]}", flush=True)
        for (ck, sims), parts in sp_parts.items():
            parts.sort(key=lambda x: x[0])
            records = [sum((p[1][k] for p in parts), []) for k in range(4)]
            rounds = sum((p[2] for p in parts), [])
            prof = {"checkpoint": ck, "sims": sims, "games": len(rounds), "trading": parts[0][4],
                    "mean_rounds": float(np.mean(rounds)), "truncated": sum(p[3] for p in parts),
                    "profiles": {f"agent{k}": summarize(records[k]) for k in range(4)}}
            n_games = args.games if sims == 0 else args.search_games
            cache_path(cache, "selfplay", ck, sims, n_games).write_text(json.dumps(prof))
        for (ck, sims), parts in bot_parts.items():
            by_agent = {k: [] for k in range(4)}
            for k, start, games in sorted(parts, key=lambda x: (x[0], x[1])):
                by_agent[k] += games
            n_games = args.bot_games if sims == 0 else args.search_bot_games
            cache_path(cache, "bots", ck, sims, n_games).write_text(json.dumps(by_agent))
    for col in cols:
        if col["kind"] != "profile":
            col["profiles"] = [json.load(open(wanted[("sp", ck, col["sims"])])) for ck in col["ckpts"]]
        col["bots"] = [json.load(open(wanted[("bots", ck, col["sims"])])) for ck in col["ckpts"]
                       if ("bots", ck, col["sims"]) in wanted]


def _dispatch(t):
    kind, task = t
    return kind, (selfplay_task(task) if kind == "sp" else bots_task(task))


# ------------------------------------------------------------------ table
def column_values(col):
    """row label -> list of per-run values (each the mean over the run's 4 agents)."""
    vals = {}
    for _, label, f, _ in ROWS:
        per_run = []
        for prof in col["profiles"]:
            g = {"rounds": prof["mean_rounds"], "trading": prof["trading"]}
            xs = [f(p, g) for p in prof["profiles"].values()]
            xs = [x for x in xs if x is not None and np.isfinite(x)]
            per_run.append(float(np.mean(xs)) if xs else None)
        vals[label] = [v for v in per_run if v is not None]
    for _, label, key, _ in BOT_ROWS:
        vals[label] = [float(np.mean([g[key] for games in b.values() for g in games])) for b in col.get("bots", [])]
    return vals


def fmt(v, kind, ci=False):
    if not v:
        return "–"
    m = float(np.mean(v))
    k, unit, d = (100, "%", 0) if kind == "%" else (1, "", kind)
    s = f"{m * k:.{d}f}{unit}"
    if ci and len(v) > 1:
        from scipy import stats
        h = stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))
        s += f" ± {h * k:.{d}f}"
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--col", action="append",
                    help='"label|source" (see above): one table with exactly these columns. Default: one table per '
                         '--conds condition, the 5 original columns + PPO / SAC (+ MCTS) of that condition')
    ap.add_argument("--rq2", nargs="*", metavar="COND",
                    help="instead of the default table: one table per RQ2 condition (default none shared "
                         "interleave) with the original columns + PPO / SAC (+ MCTS) of that condition")
    ap.add_argument("--sims", type=int, default=16, help="MCTS simulations per decision for the + MCTS columns")
    ap.add_argument("--games", type=int, default=100, help="self-play games per checkpoint (as the original table)")
    ap.add_argument("--search-games", type=int, default=10, help="self-play games per checkpoint with MCTS")
    ap.add_argument("--bot-games", type=int, default=40, help="vs-bot games per agent")
    ap.add_argument("--search-bot-games", type=int, default=10, help="vs-bot games per agent with MCTS")
    ap.add_argument("--chunk", type=int, default=5, help="games per worker task")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/gameplay_table")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    if args.col:
        tables = {"custom": args.col}
    elif args.rq2 is not None:
        tables = {c: ORIGINAL_COLS + [t.format(c=c) for t in CONDITION_COLS] for c in (args.rq2 or
                                                                                   ["none", "shared", "interleave"])}
    else:   # the original table, each column followed by the same checkpoint playing with MCTS
        tables = {"mcts": [x for spec in TABLE_COLS
                           for x in (spec, spec.replace("|", f" + MCTS{args.sims}|", 1) + f"@{args.sims}")]}
    cols_by_spec = {}
    for name, specs in tables.items():
        for spec in specs:
            if spec in cols_by_spec:
                continue
            col = parse_col(spec)
            if not col["ckpts"]:
                print(f"skipping {col['label']!r}: no finished runs yet")
                continue
            cols_by_spec[spec] = col
    run_games(list(cols_by_spec.values()), args, out / "cache")
    for name, specs in tables.items():
        cols = [cols_by_spec[s] for s in specs if s in cols_by_spec]
        write_table(cols, args, out, "table" if name in ("custom", "mcts") else f"table_{name}",
                    "original experiments with and without MCTS" if name == "mcts" else name)


def write_table(cols, args, out, stem, name):
    values = [column_values(c) for c in cols]
    rows = [(s, l, k) for s, l, _, k in ROWS] + [(s, l, k) for s, l, _, k in BOT_ROWS]

    def table(ci):
        head = "| Section | Metric (per game) | " + " | ".join(c["label"] for c in cols) + " |"
        lines = [head, "|" + "---|" * (len(cols) + 2)]
        lines.append("| | *runs (seeds)* | " + " | ".join(str(len(c["profiles"])) for c in cols) + " |")
        lines.append("| | *MCTS sims / decision* | " + " | ".join(str(c["sims"]) for c in cols) + " |")
        lines.append("| | *self-play games per run* | " + " | ".join(str(c["profiles"][0]["games"]) for c in cols) + " |")
        last = None
        for section, label, kind in rows:
            cells = [fmt(v[label], kind, ci) for v in values]
            lines.append(f"| {section if section != last else ''} | {label} | " + " | ".join(cells) + " |")
            last = section
        return "\n".join(lines) + "\n"

    note = ("Self-play profiles (4 copies of the checkpoint, sampled actions, game seeds 0..N-1), means over the "
            "4 agents; multi-run columns average the runs (final checkpoints of finished runs). 'vs bots': each "
            f"agent alone with {BOT_TABLE} ({args.bot_games} games per agent; {args.search_bot_games} with MCTS).\n\n")
    title = f"# Game-play comparison: {name}\n\n"
    (out / f"{stem}.md").write_text(title + note + table(False))
    (out / f"{stem}_ci.md").write_text(title.replace("\n\n", " (± 95% CI over runs)\n\n") + note + table(True))
    with open(out / f"{stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "metric"] + [c["label"] for c in cols])
        for section, label, kind in rows:
            w.writerow([section, label] + [f"{np.mean(v[label]):.4f}" if v[label] else "" for v in values])
    print(f"\n== {name}\n" + table(False))
    print(f"wrote {out / (stem + '.md')}, {stem}_ci.md, {stem}.csv")

if __name__ == "__main__":
    main()
