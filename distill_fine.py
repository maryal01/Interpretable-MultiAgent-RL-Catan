"""RQ2 fine-grained distillation: *which* option each agent prefers inside every kind of
decision, and what policy types (archetypes) that reveals for none / interleave / shared.

    python distill_fine.py                                   # 500-iteration runs -> results/rq2_long_distill_fine
    python distill_fine.py --strategies none interleave interleave_c10 shared

distill_rq2.py showed that the *type* of move on a turn (offer, build, bank trade) is the same
for every agent: it is fixed by what is legal. The differences are inside a type. Here, in
self-play games of each run, every agent's policy is read on the same states, and within each
decision kind the agent's probabilities over the legal options of that kind are summarised
as preferences:

  opening     initial settlement:  share of the spot's pips per resource, total pips, port
  settlement  later settlement:    same spot attributes
  city        which settlement to upgrade: same spot attributes
  bank_get    bank trade: resource received          bank_give: resource handed over
  offer_ask   trade offer (trading on): resource asked   offer_give: resource offered
  discard     resource discarded on a 7
  robber      robbing the leader, pips blocked, blocking its own spot
  answer      probability of accepting an offer (trading on)
  road        (no attributes; only how often agents pick the same edge)

All agents are evaluated on all states of their run (not only their own), so profile
differences are differences of policy, not of the situations each agent ran into.

Per agent the preferences form a profile vector. Outputs (<out>/figures):
  1_fine_disagreement.png   per decision kind: how often two agents of a run pick a different option
  2_profiles_<setting>.png  every agent's preferences, relative to the average agent
  3_archetypes.png          profiles in 2-D (PCA) + k-means clusters, per setting
  4_within_run_spread.png   how far apart the 4 agents of a run are in profile space
plus trees/<setting>_<run>.txt (per agent: depth-3 trees for which resource it buys at the
bank and what it discards, over hand features), clusters.md and summary.md.
"""
from __future__ import annotations

import argparse
import itertools
import os
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from distill_rq2 import DERIVED, RES, derived, feature_spec, finish
from plot_rq2 import DIVERGING, INK, INK2, MUTED, SURFACE, mean_ci, style_of

KINDS = ["opening", "settlement", "city", "road", "bank", "offer", "discard", "robber", "answer"]
SPOT = [f"{r.lower()}" for r in RES] + ["pips", "port"]
ATTRS = {  # attribute names per decision kind (bank and offer give two blocks each)
    "opening": SPOT, "settlement": SPOT, "city": SPOT, "road": [],
    "bank": [f"get_{r.lower()}" for r in RES] + [f"give_{r.lower()}" for r in RES],
    "offer": [f"ask_{r.lower()}" for r in RES] + [f"give_{r.lower()}" for r in RES],
    "discard": [r.lower() for r in RES],
    "robber": ["rob_leader", "pips_blocked", "blocks_self"],
    "answer": ["accept"],
}
MAXA = max(len(v) for v in ATTRS.values())


# ------------------------------------------------------------------ self-play
def collect(task):
    setting, run_dir, ckpt, games, seed0 = task
    import torch
    torch.set_num_threads(1)
    from catanatron.models.enums import CITY, SETTLEMENT, ActionPrompt
    from catanatron.models.player import Player
    from catanatron.state_functions import get_visible_victory_points, player_has_rolled
    from catan_env import CatanCore
    from distill_rq2 import TYPE_TO_CHOICE
    from profile_policies import config_for_checkpoint, pips
    from runeval import load_policy_net

    core = CatanCore(config_for_checkpoint(ckpt))
    net, _ = load_policy_net(ckpt, core)
    n = core.n_agents
    names_idx = {nm: i for i, nm in enumerate(core.feature_names)}
    sel, sel_names = feature_spec(core.feature_names)
    choice_of_action = np.array([TYPE_TO_CHOICE.get(t.name, "other") for t, _ in core.action_table])
    tname = np.array([t.name for t, _ in core.action_table])
    idx = {k: np.flatnonzero(tname == k) for k in set(tname)}
    A = core.n_actions
    # static attribute matrices [A, MAXA]
    static = {k: np.zeros((A, MAXA), np.float32) for k in ("bank", "offer", "discard")}
    for i in idx["MARITIME_TRADE"]:
        v = core.action_table[i][1]
        static["bank"][i, RES.index(v[4])] = 1
        give = [r for r in v[:4] if r is not None]
        static["bank"][i, 5 + RES.index(give[0])] = 1
    for i in idx.get("OFFER_TRADE", []):
        v = np.array(core.action_table[i][1], np.float32)
        static["offer"][i, :5] = v[5:] / v[5:].sum()   # asked (what the offerer wants)
        static["offer"][i, 5:10] = v[:5] / v[:5].sum()  # given
    for i in idx["DISCARD_RESOURCE"]:
        static["discard"][i, RES.index(core.action_table[i][1])] = 1

    rec = {"kind": [], "actor": [], "state": [], "attrs": [], "pick": [], "X": []}
    counter = [0]

    def spot_matrix(game):
        m = game.state.board.map
        ports = set().union(*m.port_nodes.values())
        M = np.zeros((A, MAXA), np.float32)
        for t in ("BUILD_SETTLEMENT", "BUILD_CITY"):
            for i in idx[t]:
                node = core.action_table[i][1]
                for tile in m.adjacent_tiles[node]:
                    if tile.resource is not None:
                        M[i, RES.index(tile.resource)] += pips(tile.number)
                M[i, 5] = M[i, :5].sum()
                M[i, :5] /= max(M[i, 5], 1)
                M[i, 6] = float(node in ports)
        return M

    def robber_matrix(game, agent, legal):
        st, m = game.state, game.state.board.map
        me = core.colors[agent]
        vps = {c: get_visible_victory_points(st, c) for c in core.colors}
        lead = max(v for c, v in vps.items() if c != me)
        mine = {node for node, (c, _) in st.board.buildings.items() if c == me}
        M = np.zeros((A, MAXA), np.float32)
        for i in legal:
            coord, victim = core.action_table[i][1]
            tile = m.land_tiles[coord]
            M[i, 1] = pips(tile.number)
            M[i, 2] = float(bool(mine & set(tile.nodes.values())))
            if victim is not None:
                v = core._absolute(game, me, core.colors.index(victim))
                M[i, 0] = float(vps[v] >= lead)
        return M

    class Recorder(Player):
        def __init__(self, color, spots):
            super().__init__(color)
            self.agent, self.spots = core.colors.index(color), spots

        def decide(self, game, playable_actions):
            k, st = self.agent, game.state
            obs = core.observation(game, k)
            mask = core.legal_action_mask(game, k)
            with torch.no_grad():
                logits = net(torch.as_tensor(obs).expand(n, -1)).masked_fill(~torch.as_tensor(mask), -1e9)
            p = torch.softmax(logits, -1).numpy()
            index = int(torch.distributions.Categorical(logits=logits[k]).sample())
            subs = []   # (kind, legal option indices, attribute matrix)
            prompt = st.current_prompt
            if prompt == ActionPrompt.BUILD_INITIAL_SETTLEMENT:
                subs.append(("opening", np.flatnonzero(mask), self.spots))
            elif prompt == ActionPrompt.DISCARD:
                subs.append(("discard", np.flatnonzero(mask), static["discard"]))
            elif prompt == ActionPrompt.MOVE_ROBBER:
                legal = np.flatnonzero(mask)
                subs.append(("robber", legal, robber_matrix(game, k, legal)))
            elif st.is_resolving_trade and prompt == ActionPrompt.DECIDE_TRADE and mask[idx["ACCEPT_TRADE"]].any():
                M = np.zeros((A, MAXA), np.float32)
                M[idx["ACCEPT_TRADE"], 0] = 1
                subs.append(("answer", np.concatenate([idx["ACCEPT_TRADE"], idx["REJECT_TRADE"]]), M))
            elif (prompt == ActionPrompt.PLAY_TURN and not st.is_resolving_trade
                  and player_has_rolled(st, st.current_color())):
                for kind, t, M in (("settlement", "BUILD_SETTLEMENT", self.spots), ("city", "BUILD_CITY", self.spots),
                                   ("road", "BUILD_ROAD", None), ("bank", "MARITIME_TRADE", static["bank"]),
                                   ("offer", "OFFER_TRADE", static["offer"])):
                    if t in idx:
                        legal = idx[t][mask[idx[t]]]
                        subs.append((kind, legal, M))
            subs = [s for s in subs if len(s[1]) >= 2]
            if subs:
                x = list(obs[sel]) + derived(obs, mask, names_idx, choice_of_action)
                for kind, legal, M in subs:
                    q = p[:, legal]
                    q = q / q.sum(1, keepdims=True)                       # [n, L] within this kind
                    attrs = q @ M[legal] if M is not None else np.zeros((n, MAXA), np.float32)
                    if kind == "answer":
                        attrs = p[:, legal] @ M[legal] / p[:, legal].sum(1, keepdims=True)
                    rec["kind"].append(kind)
                    rec["actor"].append(k)
                    rec["state"].append(counter[0])
                    rec["attrs"].append(attrs)
                    rec["pick"].append(legal[q.argmax(1)])
                    rec["X"].append(x)
                counter[0] += 1
            return core.index_to_action(game, index, k)

    torch.manual_seed(seed0)
    for g in range(games):
        game = core.new_game(seed0 + g)
        spots = spot_matrix(game)
        game = core.new_game(seed0 + g, players=[Recorder(c, spots) for c in core.colors])
        while not core.is_over(game):
            game.play_tick()
            core.skip_forced_rejects(game)
    return {"setting": setting, "run": Path(run_dir).name, "kind": np.array(rec["kind"]),
            "actor": np.array(rec["actor"]), "state": np.array(rec["state"]),
            "attrs": np.array(rec["attrs"], np.float32), "pick": np.array(rec["pick"]),
            "X": np.array(rec["X"], np.float32), "feature_names": np.array(sel_names + DERIVED)}


def gather(args, out: Path):
    tasks, have = [], {}
    for setting in ("off", "on"):
        for s in args.strategies:
            for run in sorted(Path(getattr(args, setting)).glob(f"runs/{s}_s*")):
                if run.name.rsplit("_s", 1)[0] != s:
                    continue
                path = out / "data" / f"{setting}_{run.name}.npz"
                if path.exists():
                    have[(setting, run.name)] = path
                else:
                    tasks.append((setting, str(run), str(sorted(run.glob("iter_0*.pt"))[-1]), args.games, args.seed))
    if tasks:
        print(f"  self-play: {len(tasks)} runs x {args.games} games")
        os.environ["PYTHONHASHSEED"] = "0"
        with Pool(args.workers) as pool:
            for r in pool.imap_unordered(collect, tasks):
                path = out / "data" / f"{r['setting']}_{r['run']}.npz"
                np.savez_compressed(path, **{k: v for k, v in r.items() if k not in ("setting", "run")})
                have[(r["setting"], r["run"])] = path
                print(f"    {r['setting']} {r['run']}: {len(r['kind'])} sub-decisions")
    return {k: dict(np.load(p)) for k, p in have.items()}


# ------------------------------------------------------------------ profiles
def profile_columns(setting):
    cols = []
    for kind in KINDS:
        if setting == "off" and kind in ("offer", "answer"):
            continue
        for a in ATTRS[kind]:
            cols.append((kind, a))
    return cols


def run_profiles(d, setting):
    """[4, n_cols] mean preference of every agent over all states of the run, per decision kind."""
    cols = profile_columns(setting)
    n = d["attrs"].shape[1]
    P = np.full((n, len(cols)), np.nan)
    for j, (kind, a) in enumerate(cols):
        sel = d["kind"] == kind
        if sel.sum():
            P[:, j] = d["attrs"][sel][:, :, ATTRS[kind].index(a)].mean(0)
    return P, cols


def fine_disagreement(d):
    out = {}
    for kind in KINDS:
        sel = d["kind"] == kind
        if sel.sum() < 20:
            continue
        pk = d["pick"][sel]
        out[kind] = float(np.mean([(pk[:, a] != pk[:, b]).mean() for a, b in itertools.combinations(range(pk.shape[1]), 2)]))
    return out


def trees(d, setting, run, out: Path, depth=3):
    from sklearn.tree import DecisionTreeClassifier, export_text
    names = [str(x) for x in d["feature_names"]]
    L = [f"# {run}, trading {setting}: per-agent trees for fine-grained choices", ""]
    for kind, block, label in (("bank", slice(0, 5), "resource received in a bank trade"),
                               ("discard", slice(0, 5), "resource discarded"),
                               ("offer", slice(0, 5), "resource asked for in an offer")):
        sel = d["kind"] == kind
        if sel.sum() < 60:
            continue
        L += [f"## {label} ({sel.sum()} states, all agents on the same states)", ""]
        X = d["X"][sel]
        for k in range(d["attrs"].shape[1]):
            y = d["attrs"][sel][:, k, block].argmax(1)
            if len(set(y)) < 2:
                L += [f"### agent {k}: always {RES[y[0]].lower()}", ""]
                continue
            t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=max(10, len(y) // 100), random_state=0).fit(X, y)
            txt = export_text(t, feature_names=names, spacing=3, decimals=1)
            for c in t.classes_:
                txt = txt.replace(f"class: {c}\n", f"-> {RES[int(c)].lower()}\n")
            share = np.bincount(y, minlength=5) / len(y)
            L += [f"### agent {k} (fidelity {(t.predict(X) == y).mean():.0%}; "
                  + ", ".join(f"{r.lower()} {s:.0%}" for r, s in zip(RES, share) if s > 0) + ")", txt]
    (out / "trees" / f"{setting}_{run}.txt").write_text("\n".join(L))


# ------------------------------------------------------------------ figures
def fig_disagreement(D, strategies, out):
    kinds = [k for k in KINDS if any(k in v for v in D.values())]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, setting in zip(axes, ("off", "on")):
        w = 0.8 / len(strategies)
        for i, s in enumerate(strategies):
            col, _ = style_of(s, {})
            ms, hs = [], []
            for k in kinds:
                vals = [v[k] for (st, run), v in D.items() if st == setting and run.rsplit("_s", 1)[0] == s and k in v]
                m, h = (float(x[0]) for x in mean_ci(np.array(vals)[:, None])) if vals else (np.nan, np.nan)
                ms.append(m)
                hs.append(h)
            x = np.arange(len(kinds)) + (i - (len(strategies) - 1) / 2) * w
            ax.bar(x, ms, width=w * 0.9, color=col, label=s)
            ax.errorbar(x, ms, yerr=hs, fmt="none", color=INK2, lw=1, capsize=1.5)
        ax.set_xticks(range(len(kinds)), kinds, rotation=25, ha="right")
        ax.set_title(f"Trading {setting}")
        ax.set_ylim(0, 1.0)  # disagreement is a share; CIs can overshoot with 3 seeds
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("agents pick a different option")
    # one legend under both panels; finish()'s tight_layout ignores figure legends, so lay out by hand
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(strategies), fontsize=9, frameon=False)
    title = "Where do the agents of a run disagree? (exact option, same state)"
    sub = ("For each kind of decision: share of states where two agents of the same run would pick a different option "
           "(most probable option within that kind), mean over the 6 pairs; bars = mean of 3 seeds with 95% CI.")
    h = fig.get_figheight()
    fig.text(0.012, 0.985, title, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.012, 0.985 - 0.36 / h, sub, ha="left", va="top", fontsize=9, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.45 / h, 1, 1 - 0.75 / h))
    fig.savefig(out / "1_fine_disagreement.png", dpi=200)
    plt.close(fig)
    print(f"  wrote {out / '1_fine_disagreement.png'}")


def fig_profiles(P, cols, labels, seps, setting, out):
    dev = P - np.nanmean(P, 0)
    scale = np.nanstd(P, 0)
    scale[scale == 0] = 1
    Z = dev / scale
    fig, ax = plt.subplots(figsize=(0.33 * len(cols) + 3.5, 0.24 * len(labels) + 2.6))
    ax.imshow(np.clip(Z, -2.5, 2.5), aspect="auto", cmap=DIVERGING.reversed(), vmin=-2.5, vmax=2.5)
    for i, j in itertools.product(range(P.shape[0]), range(P.shape[1])):
        v, a = P[i, j], cols[j][1]
        txt = f"{v:.1f}" if a in ("pips", "pips_blocked") else f"{v * 100:.0f}"
        ax.text(j, i, txt, ha="center", va="center", fontsize=5.2, color="white" if abs(Z[i, j]) > 1.6 else INK2)
    for y in seps[:-1]:
        ax.axhline(y - 0.5, color=INK, lw=1.5)
    kinds = [c[0] for c in cols]
    for j in range(1, len(cols)):
        if kinds[j] != kinds[j - 1]:
            ax.axvline(j - 0.5, color=SURFACE, lw=3)
    ax.set_xticks(range(len(cols)), [f"{k}: {a}" for k, a in cols], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.grid(False)
    finish(fig, out / f"2_profiles_{setting}.png", f"Every agent's fine-grained preferences (trading {setting})",
           "Numbers = the agent's preference (% of probability, or pips), averaged over all states of its run. "
           "Colour = how far it is from the average agent (z-score; blue above, red below). Spot columns: share of "
           "the chosen spot's pips per resource, total pips, % at a port.")


def fig_archetypes(profiles, strategies, out, clusters):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, setting in zip(axes, ("off", "on")):
        P, cols, labels, runs = profiles[setting]
        Z, comp, evr = clusters[setting]["Z"], clusters[setting]["xy"], clusters[setting]["evr"]
        lab = clusters[setting]["labels"]
        for c in sorted(set(lab)):
            pts = comp[lab == c]
            cx, cy = pts.mean(0)
            r = np.sqrt(((pts - [cx, cy]) ** 2).sum(1)).max() + 0.4
            ax.add_patch(plt.Circle((cx, cy), r, fill=False, ls=":", color=MUTED, lw=1))
            ax.text(cx, cy + r, f"type {c + 1}", ha="center", va="bottom", fontsize=9, color=INK2, fontweight="bold")
        for run in sorted(set(runs)):
            m = np.array([r == run for r in runs])
            s = run.rsplit("_s", 1)[0]
            col, mk = style_of(s, {})
            cen = comp[m].mean(0)
            for p in comp[m]:
                ax.plot([cen[0], p[0]], [cen[1], p[1]], color=col, lw=0.6, alpha=0.5)
            ax.scatter(comp[m, 0], comp[m, 1], color=col, marker=mk, s=42, edgecolors=SURFACE, linewidths=0.8,
                       zorder=3)
        ax.set_title(f"Trading {setting}")
        ax.set_xlabel(f"PC1 ({evr[0]:.0%} of variance)")
        ax.set_ylabel(f"PC2 ({evr[1]:.0%} of variance)")
    h = [plt.Line2D([], [], color=style_of(s, {})[0], marker=style_of(s, {})[1], ls="", markersize=8, label=s)
         for s in strategies]
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    finish(fig, out / "3_archetypes.png", "Policy types: agents placed by their fine-grained preferences",
           "PCA of the standardised profiles (one point per agent; thin lines join the 4 agents of a run to their "
           "centre). Dotted circles = k-means clusters (policy types, described in clusters.md). shared runs "
           "collapse to a single point.")


def fig_spread(profiles, clusters, strategies, out):
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, s in enumerate(strategies):
        col, _ = style_of(s, {})
        for j, (setting, filled) in enumerate((("off", True), ("on", False))):
            P, cols, labels, runs = profiles[setting]
            Z = clusters[setting]["Z"]
            vals = []
            for run in sorted(set(r for r in runs if r.rsplit("_s", 1)[0] == s)):
                m = np.array([r == run for r in runs])
                z = Z[m]
                vals.append(np.mean([np.linalg.norm(z[a] - z[b]) for a, b in itertools.combinations(range(len(z)), 2)]))
            if not vals:
                continue
            x = i + (j - 0.5) * 0.36
            mm, hh = (float(v[0]) for v in mean_ci(np.array(vals)[:, None]))
            ax.bar(x, mm, width=0.32, color=col if filled else SURFACE, edgecolor=col, lw=1.6)
            ax.errorbar(x, mm, yerr=hh, color=INK2, lw=1, capsize=2)
            ax.scatter([x] * len(vals), vals, color=INK2, s=9, zorder=3)
    ax.set_xticks(range(len(strategies)), strategies)
    ax.set_ylabel("mean distance between\nthe 4 agents' profiles")
    ax.grid(axis="x", visible=False)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=INK2, edgecolor=INK2, label="trading off"),
         plt.Rectangle((0, 0), 1, 1, facecolor=SURFACE, edgecolor=INK2, label="trading on")]
    ax.legend(handles=h, fontsize=9)
    finish(fig, out / "4_within_run_spread.png", "How different are the agents of one run? (fine-grained profiles)",
           "Mean pairwise Euclidean distance between the 4 agents' standardised profiles; bars = mean of 3 seeds "
           "with 95% CI, dots = seeds.")


# ------------------------------------------------------------------ clustering
def cluster(P, cols, max_k=6, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    keep = ~np.isnan(P).any(0) & (np.nanstd(P, 0) > 0)
    Z = (P[:, keep] - P[:, keep].mean(0)) / P[:, keep].std(0)
    pca = PCA(n_components=2, random_state=seed).fit(Z)
    best = (None, -1, None)
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        s = silhouette_score(Z, km.labels_)
        if s > best[1]:
            best = (k, s, km)
    return {"Z": Z, "cols": [c for c, kp in zip(cols, keep) if kp], "xy": pca.transform(Z),
            "evr": pca.explained_variance_ratio_, "labels": best[2].labels_, "k": best[0], "sil": best[1],
            "centers": best[2].cluster_centers_}


def describe(cl, P, cols, labels_txt):
    L = []
    keep_cols = cl["cols"]
    for c in range(cl["k"]):
        m = cl["labels"] == c
        cen = cl["centers"][c]
        top = np.argsort(-np.abs(cen))[:6]
        members = [labels_txt[i] for i in np.flatnonzero(m)]
        strat = {}
        for t in members:
            s = t.split("_s")[0]
            strat[s] = strat.get(s, 0) + 1
        L.append(f"### type {c + 1}: {m.sum()} agents (" + ", ".join(f"{s} {v}" for s, v in strat.items()) + ")")
        L.append("Most distinctive preferences (z-score vs all agents; value = type mean):")
        for j in top:
            kind, a = keep_cols[j]
            full = cols.index((kind, a))
            v = np.nanmean(P[m, full])
            val = f"{v:.1f} pips" if a in ("pips", "pips_blocked") else f"{v:.0%}"
            L.append(f"- {kind} {a}: {'higher' if cen[j] > 0 else 'lower'} ({cen[j]:+.1f} sd; {val})")
        L.append("Members: " + ", ".join(members))
        L.append("")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--off", default="results/rq2_long_notrade")
    ap.add_argument("--on", default="results/rq2_long_trading")
    ap.add_argument("--out", default="results/rq2_long_distill_fine")
    ap.add_argument("--strategies", nargs="+", default=["none", "interleave", "shared"])
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--seed", type=int, default=50000)
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()
    out = Path(args.out)
    for sub in ("data", "trees", "figures"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    data = gather(args, out)
    data = {k: v for k, v in data.items() if k[1].rsplit("_s", 1)[0] in args.strategies}

    D = {k: fine_disagreement(d) for k, d in data.items()}
    profiles, clusters = {}, {}
    md = ["# Policy types from fine-grained distillation", "",
          f"`distill_fine.py`, final checkpoints, {args.games} self-play games per run; k-means on standardised "
          "profiles, k chosen by silhouette.", ""]
    for setting in ("off", "on"):
        rows, labels, runs, seps = [], [], [], []
        for s in args.strategies:
            for (st, run), d in sorted(data.items()):
                if st != setting or run.rsplit("_s", 1)[0] != s:
                    continue
                P, cols = run_profiles(d, setting)
                for k in range(P.shape[0]):
                    rows.append(P[k])
                    labels.append(f"{run}  agent {k}")
                    runs.append(run)
                trees(d, setting, run, out)
            seps.append(len(rows))
        P = np.array(rows)
        profiles[setting] = (P, cols, labels, runs)
        fig_profiles(P, cols, labels, seps, setting, out / "figures")
        clusters[setting] = cluster(P, cols)
        cl = clusters[setting]
        md += [f"## Trading {setting}: {cl['k']} types (silhouette {cl['sil']:.2f})", ""]
        md += describe(cl, P, cols, labels)
    (out / "clusters.md").write_text("\n".join(md) + "\n")
    print(f"  wrote {out / 'clusters.md'}")
    fig_disagreement(D, args.strategies, out / "figures")
    fig_archetypes(profiles, args.strategies, out / "figures", clusters)
    fig_spread(profiles, clusters, args.strategies, out / "figures")

    S = ["# Fine-grained distillation summary", "", "## Exact-option disagreement between agents of a run (mean of 3 seeds)", "",
         "| trading | strategy | " + " | ".join(KINDS) + " |", "|---|---|" + "---|" * len(KINDS)]
    for setting in ("off", "on"):
        for s in args.strategies:
            vals = [v for (st, run), v in D.items() if st == setting and run.rsplit("_s", 1)[0] == s]
            S.append(f"| {setting} | {s} | " + " | ".join(
                f"{np.mean([v[k] for v in vals if k in v]):.0%}" if any(k in v for v in vals) else "-" for k in KINDS) + " |")
    (out / "summary.md").write_text("\n".join(S) + "\n\nPolicy types: see clusters.md.\n")
    print(f"  wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
