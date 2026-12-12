"""RQ2 policy distillation: what kinds of policies do none / interleave / shared learn,
with and without trading, and how do the 4 agents of one run differ?

    python distill_rq2.py                                   # 500-iteration runs -> results/rq2_long_distill
    python distill_rq2.py --strategies none interleave shared interleave_c10 --games 60

For every run <strategy>_s<seed> (final checkpoint) and both trading settings:

1. Self-play: the run's 4 agents play --games games against each other (common game seeds,
   actions sampled as in training). At every *strategic* decision we record the state and
   every agent's choice on that same state:
     turn    the acting agent's own turn after rolling, >= 2 legal moves: build a settlement /
             city / road, buy a dev card, play a dev card, bank trade, offer a trade, end turn
     answer  (trading on) someone offered the acting agent a trade it can accept: accept / reject
   A choice is the action *type* with the most probability mass (probabilities summed over all
   actions of that type, so 72 separate road moves count as one "road" option).
2. Distillation (VIPER-style): per agent, a decision tree (depth --depth) is fitted to the
   agent's choices on the states it visited itself, over readable features only: own hand,
   VPs, pieces left, dev cards, opponents' public VPs and hand sizes, bank, what is legal now
   and, for answers, the offer. Board-position features (nodes, edges, tiles) are left out.
   Fidelity = accuracy on a held-out 25% of the states.
3. Diversity of the distilled policies:
     action mix        share of each choice per agent (what style it plays)
     disagreement      on the same states, how often two agents of a run choose differently
     tree features     which features each agent's tree splits on (importance)

Outputs in <out>: trees/<setting>_<run>.txt (all agents' trees + action mix), data/*.npz
(cached decisions; delete to re-collect), figures/*.png, summary.md.
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import os
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_rq2 import INK, INK2, MUTED, SEQUENTIAL, SURFACE, mean_ci, style_of

SETTINGS = {"off": "results/rq2_long_notrade", "on": "results/rq2_long_trading"}
TURN_CHOICES = ["settlement", "city", "road", "buy_dev", "play_dev", "bank_trade", "offer_trade", "end_turn"]
ANSWER_CHOICES = ["accept", "reject"]
TYPE_TO_CHOICE = {
    "BUILD_SETTLEMENT": "settlement", "BUILD_CITY": "city", "BUILD_ROAD": "road",
    "BUY_DEVELOPMENT_CARD": "buy_dev", "PLAY_KNIGHT_CARD": "play_dev", "PLAY_YEAR_OF_PLENTY": "play_dev",
    "PLAY_MONOPOLY": "play_dev", "PLAY_ROAD_BUILDING": "play_dev", "MARITIME_TRADE": "bank_trade",
    "OFFER_TRADE": "offer_trade", "END_TURN": "end_turn", "ACCEPT_TRADE": "accept", "REJECT_TRADE": "reject",
}
RES = ["WOOD", "BRICK", "SHEEP", "WHEAT", "ORE"]


# ------------------------------------------------------------------ readable features
def feature_spec(names: list[str]):
    """(selected raw feature indices, their names). Egocentric: P0 = me, P1 = next player, ..."""
    want = [f"P0_{r}_IN_HAND" for r in RES] + [
        "P0_NUM_RESOURCES_IN_HAND", "P0_ACTUAL_VPS", "P0_SETTLEMENTS_LEFT", "P0_CITIES_LEFT", "P0_ROADS_LEFT",
        "P0_NUM_DEVS_IN_HAND", "P0_KNIGHT_IN_HAND", "P0_LONGEST_ROAD_LENGTH", "P0_HAS_ROAD", "P0_HAS_ARMY",
    ] + [f"P{k}_PUBLIC_VPS" for k in (1, 2, 3)] + [f"P{k}_NUM_RESOURCES_IN_HAND" for k in (1, 2, 3)] + [
        f"BANK_{r}" for r in RES] + ["BANK_DEV_CARDS"] + [
        f"TRADE_OFFER_GIVES_{r}" for r in RES] + [f"TRADE_OFFER_ASKS_{r}" for r in RES]
    idx = {n: i for i, n in enumerate(names)}
    keep = [n for n in want if n in idx]
    return [idx[n] for n in keep], keep


DERIVED = ["MAX_OPP_VPS", "VP_LEAD", "CAN_SETTLEMENT", "CAN_CITY", "CAN_ROAD", "CAN_BUY_DEV", "CAN_PLAY_DEV",
           "CAN_BANK_TRADE", "CAN_OFFER", "OFFERER_VPS", "OFFERER_IS_LEADER", "OFFER_GIVES_TOTAL"]


def derived(obs, mask, names_idx, choice_of_action):
    f = {}
    opp = [obs[names_idx[f"P{k}_PUBLIC_VPS"]] for k in (1, 2, 3)]
    f["MAX_OPP_VPS"] = max(opp)
    f["VP_LEAD"] = obs[names_idx["P0_ACTUAL_VPS"]] - max(opp)
    legal = {choice_of_action[i] for i in np.flatnonzero(mask)}
    for c, n in [("settlement", "CAN_SETTLEMENT"), ("city", "CAN_CITY"), ("road", "CAN_ROAD"),
                 ("buy_dev", "CAN_BUY_DEV"), ("play_dev", "CAN_PLAY_DEV"), ("bank_trade", "CAN_BANK_TRADE"),
                 ("offer_trade", "CAN_OFFER")]:
        f[n] = float(c in legal)
    f["OFFERER_VPS"] = f["OFFERER_IS_LEADER"] = f["OFFER_GIVES_TOTAL"] = 0.0
    if "TRADE_OFFERER_P1" in names_idx:
        for k in (1, 2, 3):
            if obs[names_idx[f"TRADE_OFFERER_P{k}"]] > 0:
                f["OFFERER_VPS"] = obs[names_idx[f"P{k}_PUBLIC_VPS"]]
                f["OFFERER_IS_LEADER"] = float(obs[names_idx[f"P{k}_PUBLIC_VPS"]] >= max(opp))
        f["OFFER_GIVES_TOTAL"] = sum(obs[names_idx[f"TRADE_OFFER_GIVES_{r}"]] for r in RES)
    return [f[n] for n in DERIVED]


# ------------------------------------------------------------------ self-play collection
def collect(task):
    """Play games with the run's 4 agents; return the recorded strategic decisions."""
    setting, run_dir, ckpt, games, seed0 = task
    import torch
    torch.set_num_threads(1)
    from catanatron.models.enums import ActionPrompt
    from catanatron.models.player import Player
    from catanatron.state_functions import player_has_rolled
    from catan_env import CatanConfig, CatanCore
    from profile_policies import config_for_checkpoint
    from runeval import load_policy_net

    config = config_for_checkpoint(ckpt)
    core = CatanCore(config)
    net, _ = load_policy_net(ckpt, core)
    n = core.n_agents
    names_idx = {nm: i for i, nm in enumerate(core.feature_names)}
    sel, sel_names = feature_spec(core.feature_names)
    choice_of_action = np.array([TYPE_TO_CHOICE.get(t.name, "other") for t, _ in core.action_table])
    turn_cols = {c: np.flatnonzero(choice_of_action == c) for c in TURN_CHOICES}
    ans_cols = {c: np.flatnonzero(choice_of_action == c) for c in ANSWER_CHOICES}
    rec = {"X": [], "kind": [], "actor": [], "probs": []}

    class Recorder(Player):
        def __init__(self, color):
            super().__init__(color)
            self.agent = core.colors.index(color)

        def decide(self, game, playable_actions):
            k = self.agent
            obs = core.observation(game, k)
            mask = core.legal_action_mask(game, k)
            with torch.no_grad():
                logits = net(torch.as_tensor(obs).expand(n, -1))        # all 4 agents on this state
            logits = logits.masked_fill(~torch.as_tensor(mask), -1e9)
            p = torch.softmax(logits, -1).numpy()                     # [n, A]
            index = int(torch.distributions.Categorical(logits=logits[k]).sample())
            st = game.state
            kind = None
            if mask.sum() >= 2:
                if (st.current_prompt == ActionPrompt.PLAY_TURN and not st.is_resolving_trade
                        and player_has_rolled(st, st.current_color())):
                    kind, cols = "turn", turn_cols
                elif st.is_resolving_trade and st.current_prompt == ActionPrompt.DECIDE_TRADE and mask[ans_cols["accept"]].any():
                    kind, cols = "answer", ans_cols
            if kind:
                x = list(obs[sel]) + derived(obs, mask, names_idx, choice_of_action)
                rec["X"].append(x)
                rec["kind"].append(kind)
                rec["actor"].append(k)
                rec["probs"].append([[p[a, c].sum() for c in cols.values()] + [0.0] * (8 - len(cols))
                                     for a in range(n)])
            return core.index_to_action(game, index, k)

    torch.manual_seed(seed0)
    for g in range(games):
        game = core.new_game(seed0 + g, players=[Recorder(c) for c in core.colors])
        while not core.is_over(game):
            game.play_tick()
            core.skip_forced_rejects(game)
    return {"setting": setting, "run": Path(run_dir).name, "feature_names": sel_names + DERIVED,
            "X": np.array(rec["X"], dtype=np.float32), "kind": np.array(rec["kind"]),
            "actor": np.array(rec["actor"]), "probs": np.array(rec["probs"], dtype=np.float32)}


def gather(args, out: Path):
    tasks, cached = [], {}
    for setting, rdir in SETTINGS.items():
        rdir = Path(getattr(args, setting))
        for s in args.strategies:
            for run in sorted(rdir.glob(f"runs/{s}_s*")):
                if run.name.rsplit("_s", 1)[0] != s:
                    continue
                ck = sorted(run.glob("iter_0*.pt"))[-1]
                path = out / "data" / f"{setting}_{run.name}.npz"
                if path.exists():
                    cached[(setting, run.name)] = path
                else:
                    tasks.append((setting, str(run), str(ck), args.games, args.seed))
    if tasks:
        print(f"  self-play: {len(tasks)} runs x {args.games} games")
        os.environ["PYTHONHASHSEED"] = "0"
        with Pool(args.workers) as pool:
            for r in pool.imap_unordered(collect, tasks):
                path = out / "data" / f"{r['setting']}_{r['run']}.npz"
                np.savez_compressed(path, X=r["X"], kind=r["kind"], actor=r["actor"], probs=r["probs"],
                                    feature_names=np.array(r["feature_names"]))
                cached[(r["setting"], r["run"])] = path
                print(f"    {r['setting']} {r['run']}: {len(r['X'])} decisions")
    data = {}
    for key, path in cached.items():
        z = np.load(path)
        data[key] = {k: z[k] for k in z.files}
    return data


# ------------------------------------------------------------------ distillation
def fit_tree(X, y, depth, seed=0):
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    if len(set(y)) < 2 or len(y) < 40:
        return None, float("nan")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(10, len(y) // 200), random_state=seed)
    t.fit(Xtr, ytr)
    fid = float((t.predict(Xte) == yte).mean())
    t.fit(X, y)
    return t, fid


def analyse_run(d, depth):
    """Per agent: action mix, tree, fidelity, importances, for 'turn' and 'answer' decisions."""
    names = [str(x) for x in d["feature_names"]]
    res = {}
    for kind, choices in (("turn", TURN_CHOICES), ("answer", ANSWER_CHOICES)):
        sel = d["kind"] == kind
        if sel.sum() == 0:
            continue
        probs = d["probs"][sel][:, :, :len(choices)]          # [M, 4, C]
        labels = probs.argmax(-1)                             # [M, 4] every agent's choice on these states
        actor = d["actor"][sel]
        X = d["X"][sel]
        agents = []
        for k in range(labels.shape[1]):
            own = actor == k
            y = labels[own, k]
            tree, fid = fit_tree(X[own], y, depth)
            mix = np.bincount(y, minlength=len(choices)) / max(len(y), 1)
            agents.append({"n": int(own.sum()), "mix": mix, "tree": tree, "fidelity": fid,
                           "importance": tree.feature_importances_ if tree is not None else np.zeros(len(names))})
        pairs = list(itertools.combinations(range(labels.shape[1]), 2))
        disagree = float(np.mean([(labels[:, a] != labels[:, b]).mean() for a, b in pairs]))
        imp = np.array([a["importance"] for a in agents])
        imp_dist = float(np.mean([np.abs(imp[a] - imp[b]).sum() / 2 for a, b in pairs]))
        res[kind] = {"choices": choices, "agents": agents, "disagree": disagree, "imp_dist": imp_dist,
                     "names": names, "n_states": int(sel.sum())}
    return res


def tree_text(tree, names, choices):
    from sklearn.tree import export_text
    classes = [choices[int(c)] for c in tree.classes_]
    txt = export_text(tree, feature_names=names, spacing=3, decimals=1)
    for i in sorted(range(len(classes)), key=lambda i: -i):
        txt = txt.replace(f"class: {tree.classes_[i]}\n", f"-> {classes[i]}\n")
    return txt


def write_trees(results, out: Path):
    for (setting, run), res in sorted(results.items()):
        L = [f"# {run}, trading {setting}: distilled decision trees (one per agent)", ""]
        for kind, r in res.items():
            L += [f"## {kind} decisions ({r['n_states']} states; disagreement between agents on the same "
                  f"states: {r['disagree']:.1%})", ""]
            L.append("action mix (share of the agent's own decisions):")
            L.append("  agent  " + "".join(f"{c:>13}" for c in r["choices"]) + "     n  fidelity")
            for k, a in enumerate(r["agents"]):
                L.append(f"  {k:>5}  " + "".join(f"{m:>13.1%}" for m in a["mix"]) +
                         f"  {a['n']:>5}  {a['fidelity']:>7.1%}")
            L.append("")
            for k, a in enumerate(r["agents"]):
                L.append(f"### agent {k} (fidelity {a['fidelity']:.1%} on held-out states)")
                L.append(tree_text(a["tree"], r["names"], r["choices"]) if a["tree"] is not None else "(no tree)")
        (out / "trees" / f"{setting}_{run}.txt").write_text("\n".join(L))


# ------------------------------------------------------------------ figures
def finish(fig, path, title, subtitle):
    fig.text(0.012, 0.985, title, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.012, 0.985 - 0.36 / fig.get_figheight(), subtitle, ha="left", va="top", fontsize=9, color=INK2,
             wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / fig.get_figheight()))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  wrote {path}")


def fig_action_mix(results, strategies, out, kind="turn"):
    choices = TURN_CHOICES if kind == "turn" else ANSWER_CHOICES
    used = {c for res in results.values() if kind in res for a in res[kind]["agents"]
            for c, m in zip(choices, a["mix"]) if m > 0}
    cols = [c for c in choices if c in used]
    settings = ("off", "on") if kind == "turn" else ("on",)
    fig, axes = plt.subplots(1, len(settings), figsize=(6.5 * len(settings), 0.25 * 4 * 3 * len(strategies) + 2.2),
                             squeeze=False)
    for ax, setting in zip(axes[0], settings):
        rows, labels, seps = [], [], []
        for s in strategies:
            for run in sorted(r for (st, r) in results if st == setting and r.rsplit("_s", 1)[0] == s):
                r = results[(setting, run)].get(kind)
                if r is None:
                    continue
                for k, a in enumerate(r["agents"]):
                    rows.append([a["mix"][choices.index(c)] for c in cols])
                    labels.append(f"{run}  agent {k}")
            seps.append(len(rows))
        if not rows:
            ax.axis("off")
            continue
        M = np.array(rows)
        im = ax.imshow(M, aspect="auto", cmap=SEQUENTIAL, vmin=0, vmax=max(0.6, M.max()))
        for i, j in itertools.product(range(M.shape[0]), range(M.shape[1])):
            ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=6.5,
                    color="white" if M[i, j] > 0.35 else INK2)
        for y in seps[:-1]:
            ax.axhline(y - 0.5, color=INK, lw=1.5)
        ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
        ax.set_yticks(range(len(labels)), labels, fontsize=7)
        ax.grid(False)
        ax.set_title(f"Trading {setting}")
    finish(fig, out / f"1_action_mix_{kind}.png",
           "What each distilled agent chooses on its own turn" if kind == "turn" else "How each agent answers trade offers",
           "Share of each agent's strategic decisions (most probable action type, in self-play with its own run). "
           "Rows = the 4 agents of each seed; black lines separate strategies. Identical rows = identical behaviour.")


def fig_disagreement(results, strategies, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    panels = [("turn", "disagree", "agents choose differently\n(own-turn decisions)"),
              ("answer", "disagree", "agents answer differently\n(trade offers, trading on)"),
              ("turn", "imp_dist", "distilled trees split on\ndifferent features (0-1)")]
    for ax, (kind, key, title) in zip(axes, panels):
        xt = []
        for i, s in enumerate(strategies):
            col, mk = style_of(s, {})
            for j, (setting, filled) in enumerate((("off", True), ("on", False))):
                vals = [res[kind][key] for (st, run), res in results.items()
                        if st == setting and run.rsplit("_s", 1)[0] == s and kind in res]
                if not vals:
                    continue
                x = i + (j - 0.5) * 0.36
                m, h = (float(v[0]) for v in mean_ci(np.array(vals)[:, None]))
                ax.bar(x, m, width=0.32, color=col if filled else SURFACE, edgecolor=col, lw=1.6)
                ax.errorbar(x, m, yerr=h, color=INK2, lw=1, capsize=2)
                ax.scatter([x] * len(vals), vals, color=INK2, s=9, zorder=3)
            xt.append(s)
        ax.set_xticks(range(len(xt)), xt)
        ax.set_title(title, fontsize=10)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)) if key == "disagree" else None
        ax.grid(axis="x", visible=False)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=INK2, edgecolor=INK2, label="trading off"),
         plt.Rectangle((0, 0), 1, 1, facecolor=SURFACE, edgecolor=INK2, label="trading on")]
    fig.legend(handles=h, loc="upper right", ncol=2, fontsize=9, bbox_to_anchor=(0.99, 0.99))
    finish(fig, out / "2_disagreement.png", "How different are the distilled policies within a run?",
           "Mean over the 6 agent pairs of a run; bars = mean of 3 seeds with 95% CI, dots = seeds. "
           "Disagreement uses all 4 agents' choices on the same states; tree difference = half the L1 distance "
           "between two agents' feature-importance vectors.")


def fig_importance(results, strategies, out, top=16):
    names = []
    blocks = {}
    for (setting, run), res in results.items():
        r = res.get("turn")
        if r is None:
            continue
        names += [n for n in r["names"] if n not in names]
        s = run.rsplit("_s", 1)[0]
        for a in r["agents"]:
            blocks.setdefault((s, setting), []).append(dict(zip(r["names"], a["importance"])))
    keys = [(s, st) for st in ("off", "on") for s in strategies if (s, st) in blocks]
    mean = np.array([[np.mean([d.get(n, 0.0) for d in blocks[k]]) for n in names] for k in keys])
    order = np.argsort(-mean.max(0))[:top]
    M = mean[:, order].T
    fig, ax = plt.subplots(figsize=(1.0 * len(keys) + 4, 0.32 * top + 2))
    ax.imshow(M, aspect="auto", cmap=SEQUENTIAL, vmin=0, vmax=M.max())
    for i, j in itertools.product(range(M.shape[0]), range(M.shape[1])):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if M[i, j] > M.max() * 0.55 else INK2)
    ax.set_xticks(range(len(keys)), [f"{s}\ntrading {st}" for s, st in keys], fontsize=8)
    ax.set_yticks(range(top), [names[i] for i in order], fontsize=8)
    ax.grid(False)
    finish(fig, out / "3_tree_features.png", "What the distilled own-turn trees look at",
           "Feature importance in each agent's tree, averaged over the 4 agents x 3 seeds of a strategy. "
           f"Top {top} features.")


def fig_fidelity(results, strategies, out):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    xt = []
    for i, s in enumerate(strategies):
        col, _ = style_of(s, {})
        for j, (setting, filled) in enumerate((("off", True), ("on", False))):
            vals = [a["fidelity"] for (st, run), res in results.items()
                    if st == setting and run.rsplit("_s", 1)[0] == s and "turn" in res
                    for a in res["turn"]["agents"]]
            if vals:
                x = i + (j - 0.5) * 0.36
                ax.bar(x, np.nanmean(vals), width=0.32, color=col if filled else SURFACE, edgecolor=col, lw=1.6)
                ax.scatter([x] * len(vals), vals, color=INK2, s=7, zorder=3)
        xt.append(s)
    ax.set_xticks(range(len(xt)), xt)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("held-out fidelity")
    ax.grid(axis="x", visible=False)
    finish(fig, out / "4_fidelity.png", "How well do the small trees mimic the networks? (own-turn decisions)",
           "Share of held-out states where the tree picks the network's most probable action type. "
           "Filled = trading off, open = trading on; dots = agents.")


def fig_trade_taste(data, strategies, out):
    """Per agent (trading on): accept rate by the resource it would receive and the one it would give."""
    rows, labels, seps = [], [], []
    for s in strategies:
        for (setting, run), d in sorted(data.items()):
            if setting != "on" or run.rsplit("_s", 1)[0] != s:
                continue
            names = [str(x) for x in d["feature_names"]]
            sel = d["kind"] == "answer"
            X, actor = d["X"][sel], d["actor"][sel]
            acc = d["probs"][sel][:, :, 0] > d["probs"][sel][:, :, 1]   # [M, 4] would accept
            for k in range(acc.shape[1]):
                own = actor == k
                row = []
                for side in ("GIVES", "ASKS"):
                    for r in RES:
                        m = own & (X[:, names.index(f"TRADE_OFFER_{side}_{r}")] > 0)
                        row.append(acc[m, k].mean() if m.sum() >= 20 else np.nan)
                row.append(acc[own, k].mean())
                rows.append(row)
                labels.append(f"{run}  agent {k}")
        seps.append(len(rows))
    if not rows:
        return
    M = np.array(rows)
    cols = [f"get {r.lower()}" for r in RES] + [f"give {r.lower()}" for r in RES] + ["overall"]
    fig, ax = plt.subplots(figsize=(10, 0.26 * len(rows) + 2.2))
    from plot_rq2 import DIVERGING
    ax.imshow(M, aspect="auto", cmap=DIVERGING.reversed(), vmin=0, vmax=1)
    for i, j in itertools.product(range(M.shape[0]), range(M.shape[1])):
        if M[i, j] == M[i, j]:
            ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(M[i, j] - 0.5) > 0.3 else INK2)
    for y in seps[:-1]:
        ax.axhline(y - 0.5, color=INK, lw=1.5)
    ax.axvline(4.5, color=SURFACE, lw=3)
    ax.axvline(9.5, color=SURFACE, lw=3)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.grid(False)
    finish(fig, out / "5_trade_taste.png", "Each agent's taste in trades (trading on)",
           "How often the agent would accept an offer (accept more probable than reject), split by the resource "
           "it would receive (get) and the one it would hand over (give). Blue = accepts, red = rejects. "
           "Each agent has its own pattern under none / interleave; under shared the 4 rows of a seed are identical.")


# ------------------------------------------------------------------ summary
def summary(results, strategies, out, args):
    L = ["# RQ2 policy distillation: none vs interleave vs shared", "",
         f"`distill_rq2.py`, final checkpoints, {args.games} self-play games per run, trees of depth {args.depth}. "
         "Values: mean over 3 seeds (± 95% CI).", "",
         "## Diversity of the distilled policies (own-turn decisions)", "",
         "| trading | strategy | disagreement | tree-feature difference | fidelity | answer disagreement |",
         "|---|---|---|---|---|---|"]
    stat = lambda xs: "-" if not xs else "{:.1%} ± {:.1%}".format(*(float(v[0]) for v in mean_ci(np.array(xs)[:, None])))
    stat2 = lambda xs: "-" if not xs else "{:.2f} ± {:.2f}".format(*(float(v[0]) for v in mean_ci(np.array(xs)[:, None])))
    for setting in ("off", "on"):
        for s in strategies:
            rs = [res for (st, run), res in results.items() if st == setting and run.rsplit("_s", 1)[0] == s]
            if not rs:
                continue
            L.append(f"| {setting} | {s} | {stat([r['turn']['disagree'] for r in rs])} | "
                     f"{stat2([r['turn']['imp_dist'] for r in rs])} | "
                     f"{np.nanmean([a['fidelity'] for r in rs for a in r['turn']['agents']]):.1%} | "
                     f"{stat([r['answer']['disagree'] for r in rs if 'answer' in r])} |")
    L += ["", "## Own-turn action mix (mean over agents and seeds)", "",
          "| trading | strategy | " + " | ".join(TURN_CHOICES) + " |", "|---|---|" + "---|" * len(TURN_CHOICES)]
    for setting in ("off", "on"):
        for s in strategies:
            mixes = [a["mix"] for (st, run), res in results.items() if st == setting
                     and run.rsplit("_s", 1)[0] == s for a in res["turn"]["agents"]]
            if mixes:
                L.append(f"| {setting} | {s} | " + " | ".join(f"{m:.1%}" for m in np.mean(mixes, 0)) + " |")
    L += ["", "Trees for every run and agent: `trees/<setting>_<run>.txt`."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print(f"  wrote {out / 'summary.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--off", default=SETTINGS["off"])
    ap.add_argument("--on", default=SETTINGS["on"])
    ap.add_argument("--out", default="results/rq2_long_distill")
    ap.add_argument("--strategies", nargs="+", default=["none", "interleave", "shared"])
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--seed", type=int, default=50000, help="first game seed (same for every run)")
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()
    out = Path(args.out)
    for sub in ("data", "trees", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    data = gather(args, out)
    results = {k: analyse_run(d, args.depth) for k, d in sorted(data.items())
               if k[1].rsplit("_s", 1)[0] in args.strategies}
    write_trees(results, out)
    fig_action_mix(results, args.strategies, out / "figures", "turn")
    fig_action_mix(results, args.strategies, out / "figures", "answer")
    fig_disagreement(results, args.strategies, out / "figures")
    fig_importance(results, args.strategies, out / "figures")
    fig_fidelity(results, args.strategies, out / "figures")
    fig_trade_taste({k: v for k, v in data.items() if k[1].rsplit("_s", 1)[0] in args.strategies},
                    args.strategies, out / "figures")
    summary(results, args.strategies, out, args)


if __name__ == "__main__":
    main()
