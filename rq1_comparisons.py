"""Reproduce RQ1 mechanism and matched-checkpoint analyses from saved run folders.

python rq1_comparisons.py mechanisms RUN_DIR
python rq1_comparisons.py compare RUN_DIR RUN_DIR [RUN_DIR ...]
"""
import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from summarize_leader_targeting import classify_file, load_game_seeds


def mechanisms(folder):
    path = folder / "robber_decisions.csv"
    decisions = classify_file(path)
    seeds = load_game_seeds(folder / "games.csv", decisions)
    # Per-game totals keep all moves from each resampled game together.
    totals = {seed: np.zeros(7) for seed in seeds}
    hands = Counter()
    policy_sum = uniform_sum = 0.0
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        for row, decision in zip(reader, decisions, strict=True):
            values = totals[decision["game_seed"]]
            actions = json.loads(row["legal_robber_actions"])
            selected = json.loads(row["selected_tile"])
            primary = decision["primary"]
            leader = primary["leader_color"]
            values[0] += 1
            if "legal_tile_production" in fields:
                score = {tuple(t["tile"]): t["opponent_blocked"] for t in json.loads(row["legal_tile_production"])}
                scores = np.array([score[tuple(a["tile"])] for a in actions])
                best = scores == scores.max()
                chosen = score[tuple(selected)]
                values[1:4] += [chosen == scores.max(), best.mean(), chosen - scores.mean()]
                if primary["eligible"]:
                    hits = np.array([a["victim_color"] == leader for a in actions])
                    values[6] += hits[best].mean()
            if not primary["eligible"]:
                continue
            values[4:6] += [1, primary["targeted_leader"]]
            uniform_sum += primary["random_legal_action_leader_probability"]
            if "victim_probabilities" in fields:
                policy_sum += json.loads(row["victim_probabilities"]).get(leader, 0)
            if "resource_cards_by_player" in fields:
                victims = {a["victim_color"] for a in actions if a["tile"] == selected} - {None}
                if leader in victims and len(victims) >= 2:
                    cards = json.loads(row["resource_cards_by_player"])
                    richest = {v for v in victims if cards[v] == max(cards[w] for w in victims)}
                    if len(richest) > 1:
                        hands["tied"] += 1
                    elif leader in richest:
                        hands["agree"] += 1
                    else:
                        chosen = row["victim_color"]
                        hands["leader" if chosen == leader else "largest_hand" if chosen in richest else "other"] += 1
    games = np.array(list(totals.values()))
    n, hits, expected, score_delta, eligible, targets, rich = games.sum(axis=0)
    print(f"Games {len(seeds)}; moves {int(n)}; primary targets {int(targets)}/{int(eligible)}")
    if eligible:
        print(f"Observed {targets/eligible:.2%}; uniform baseline {uniform_sum/eligible:.2%}")
    if "victim_probabilities" in fields and eligible:
        print(f"Mean policy probability for the leader {policy_sum/eligible:.2%}")
    if "resource_cards_by_player" in fields:
        print("Same-tile hand comparison:", {k: hands[k] for k in ("agree","tied","leader","largest_hand","other")})
    if "legal_tile_production" in fields:
        print(f"Maximum production chosen {int(hits)}/{int(n)} ({hits/n:.2%}); baseline {expected/n:.2%}")
        print(f"Mean additional resources blocked per roll {score_delta/n:.5f}")
        if eligible:
            print(f"Leader targeting under maximum-production rule {rich/eligible:.2%}")
        draws = bootstrap_totals(games)
        interval("Maximum-production selection excess (pp)", 100*(draws[:,1]-draws[:,2])/draws[:,0])
        interval("Additional resources per roll", draws[:,3]/draws[:,0])
        valid = draws[:,4] > 0
        interval("Observed minus production rule (pp)", 100*(draws[valid,5]-draws[valid,6])/draws[valid,4])
    for field in ("victim_probabilities","legal_tile_production","resource_cards_by_player"):
        if field not in fields:
            print(f"Unavailable in this log: {field}")


def bootstrap_totals(games):
    rng = np.random.default_rng(0)
    return np.concatenate([games[rng.integers(len(games), size=(100,len(games)))].sum(axis=1)
                           for _ in range(100)])


def interval(label, values):
    if len(values):
        lo, hi = np.percentile(values, [2.5,97.5])
        print(f"{label} 95% whole-game CI [{lo:+.5f}, {hi:+.5f}]")
    else:
        print(f"{label} CI unavailable")


def compare(folders):
    reference = None
    results = []
    for folder in folders:
        meta = json.loads((folder/"metadata.json").read_text())
        decisions = classify_file(folder/"robber_decisions.csv")
        seeds = load_game_seeds(folder/"games.csv", decisions)
        signature = (seeds, meta["action_selection"], meta["checkpoint_iteration"])
        if meta["status"] != "complete" or (reference is not None and signature != reference):
            raise ValueError("Comparison requires complete runs with matched seeds, policy mode and iteration")
        reference = signature
        totals = {seed: np.zeros(2) for seed in seeds}
        for d in decisions:
            p = d["primary"]
            if p["eligible"]:
                totals[d["game_seed"]] += [1, int(p["targeted_leader"]) - p["random_legal_action_leader_probability"]]
        games = np.array(list(totals.values()))
        count, delta = games.sum(axis=0)
        if not count:
            raise ValueError(f"No eligible decisions in {folder}")
        # Identical seed order and bootstrap RNG align every replicate across runs.
        counts, deltas = bootstrap_totals(games).T
        draws = np.divide(100*deltas, counts, out=np.full_like(deltas,np.nan), where=counts>0)
        results.append((folder.name, 100*delta/count, draws))
    for (first,a,x),(second,b,y) in combinations(results,2):
        print(f"{first} minus {second}: {a-b:+.2f} pp")
        diff = x-y
        interval("Paired difference (pp)", diff[np.isfinite(diff)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("mechanisms").add_argument("folder", type=Path)
    modes.add_parser("compare").add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "mechanisms":
            mechanisms(args.folder)
        elif len(args.folders) >= 2:
            compare(args.folders)
        else:
            parser.error("compare requires at least two run directories")
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"Error: {error}\n")
