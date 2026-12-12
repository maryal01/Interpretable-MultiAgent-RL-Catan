"""Imitation learning from Catanatron's value bot: behaviour cloning, then DAgger.

Gives the 4 RQ2 policy networks a strong starting point before RL. Plain RL agents
are barely better than random players, and a value bot beats random players in
every game, so against value bots RL from scratch gets no wins to learn from.

  round 0 (behaviour cloning)
      Value bots play all 4 seats for --games games. Every decision with more than
      one legal move is recorded: (observation of the acting player, legal moves,
      the bot's move).
  rounds 1..--dagger-rounds (DAgger)
      The current networks play all 4 seats (seat k = network k); at each decision
      the value bot is asked what IT would do there, and that is recorded as the
      label. With probability --beta the bot's move is played instead, which keeps
      games from dragging on while the networks are weak. Aggregating these labels
      teaches the networks to recover from the states they themselves get into,
      which plain cloning never shows them.
  After each round the networks are trained (cross-entropy on the bot's move over
  the legal moves) on all data so far, continuing from the previous round's weights.

Each network learns from its own disjoint quarter of the data, so the 4 agents start
out similar but not identical (matters for the RQ2 diversity measures). By default
(--split shuffle) the decisions are shuffled and dealt out at random; --split seat
gives network k the decisions made in seat k instead.

Trading: the value bot never offers trades and always rejects them. Copying that
would teach the networks never to trade, so trade decisions are left out entirely:
offer actions are removed from the legal moves in the loss, trade answers are never
recorded, and during DAgger the networks are not allowed to offer. Trading is left
for RL to learn (see train_rq2_curriculum.py --init).

Output <out>/ looks like a train_rq2.py run, so rq2_eval.py can evaluate it:
    args.json, iter_0000.pt (after round 0), iter_0001.pt (after DAgger round 1), ...
    log.jsonl (per epoch: train loss, validation accuracy per agent), data/round_*.npz

    python imitate.py --trading --games 2000 --dagger-rounds 2 --dagger-games 300 \\
        --out results/imitation/value_trading
    python rq2_eval.py eval results/imitation/value_trading --every 1 --opponent value,random,random \\
        --csv results/imitation/eval.csv

Run with PYTHONHASHSEED=0 for reproducible games.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torchrl.modules import MultiAgentMLP

from catan_env import CatanConfig, CatanCore
from catanatron.players.value import ValueFunctionPlayer

N_AGENTS = 4


def make_config(trading: bool) -> CatanConfig:
    return CatanConfig(num_players=N_AGENTS, map_type="BASE", vps_to_win=8, trading=trading)


def make_net(core: CatanCore) -> MultiAgentMLP:
    """Same architecture as train_rq2.py's policy (independent networks, one per agent)."""
    return MultiAgentMLP(n_agent_inputs=core.obs_dim, n_agent_outputs=core.n_actions, n_agents=core.n_agents,
                         centralised=False, share_params=False, depth=2, num_cells=256,
                         activation_class=torch.nn.Tanh)


def non_trade_mask(core: CatanCore, mask: np.ndarray) -> np.ndarray:
    """Legal moves without trade offers (everything the value bot could choose)."""
    if core.config.trading:
        mask = mask.copy()
        mask[core._offer_indices] = False
    return mask


# ------------------------------------------------------------------ data collection (worker processes)
_NET_CACHE: dict = {}


def _load_net(path: str, core: CatanCore):
    if path not in _NET_CACHE:
        net = make_net(core)
        net.load_state_dict(torch.load(path, map_location="cpu")["policy"])
        net.eval()
        _NET_CACHE.clear()
        _NET_CACHE[path] = net
    return _NET_CACHE[path]


def play_game(task):
    """One game; returns the recorded decisions and some game stats.
    task = (game_id, seed, trading, policy checkpoint or None for pure expert play, beta)."""
    game_id, seed, trading, ckpt, beta = task
    torch.set_num_threads(1)
    torch.manual_seed(seed)                     # the networks' sampled moves (DAgger) are reproducible too
    core = CatanCore(make_config(trading))
    net = _load_net(ckpt, core) if ckpt else None
    experts = [ValueFunctionPlayer(c) for c in core.colors]
    rng = np.random.default_rng(seed)
    game = core.new_game(seed)
    obs, masks, labels, agents = [], [], [], []
    expert_moves = learner_moves = 0
    while not core.is_over(game):
        agent = core.current_agent(game)
        playable = game.playable_actions
        if game.state.is_resolving_trade:        # cannot happen (nobody offers); answer like the bot would
            game.execute(experts[agent].decide(game, playable))
            core.skip_forced_rejects(game)
            continue
        expert_action = experts[agent].decide(game, playable) if len(playable) > 1 else playable[0]
        if len(playable) > 1:
            legal = non_trade_mask(core, core.legal_action_mask(game, agent))
            label = core.action_to_index(game, expert_action)
            assert legal[label], f"expert move {expert_action} not in the legal mask"
            obs.append(core.observation(game, agent).astype(np.float16))
            masks.append(legal)
            labels.append(label)
            agents.append(agent)
        if net is None or len(playable) == 1 or rng.random() < beta:
            action = expert_action
            expert_moves += 1
        else:
            legal = non_trade_mask(core, core.legal_action_mask(game, agent))
            x = torch.zeros(core.n_agents, core.obs_dim)
            x[agent] = torch.from_numpy(core.observation(game, agent))
            with torch.no_grad():
                logits = net(x)[agent].masked_fill(~torch.from_numpy(legal), float("-inf"))
            index = int(torch.distributions.Categorical(logits=logits).sample())
            action = core.index_to_action(game, index, agent)
            learner_moves += 1
        game.execute(action)
        core.skip_forced_rejects(game)
    winner = game.winning_color()
    n = len(labels)
    return {
        "obs": np.stack(obs) if n else np.zeros((0, core.obs_dim), np.float16),
        "mask": np.stack(masks) if n else np.zeros((0, core.n_actions), bool),
        "label": np.array(labels, np.int16), "agent": np.array(agents, np.int8),
        "game": np.full(n, game_id, np.int32),
        "game_id": game_id, "turns": game.state.num_turns, "truncated": winner is None,
        "expert_moves": expert_moves, "learner_moves": learner_moves,
    }


def collect(tasks, workers):
    parts = []
    t0 = time.time()
    with get_context("spawn").Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(play_game, tasks, chunksize=1), 1):
            parts.append(res)
            if i % max(1, len(tasks) // 10) == 0 or i == len(tasks):
                print(f"    {i}/{len(tasks)} games, {sum(len(p['label']) for p in parts)} decisions, "
                      f"{time.time() - t0:.0f}s", flush=True)
    parts.sort(key=lambda p: p["game_id"])     # workers finish in any order; keep data reproducible
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("obs", "mask", "label", "agent", "game")}
    stats = {"games": len(parts), "decisions": int(len(data["label"])),
             "mean_turns": float(np.mean([p["turns"] for p in parts])),
             "truncated": int(sum(p["truncated"] for p in parts)),
             "learner_move_share": float(sum(p["learner_moves"] for p in parts)
                                         / max(1, sum(p["learner_moves"] + p["expert_moves"] for p in parts)))}
    return data, stats


# ------------------------------------------------------------------ training
def assign_shards(data, split: str, seed: int, rnd: int) -> np.ndarray:
    """Which network learns from each decision of one round's data.

    shuffle: the round's decisions are shuffled (seeded by --seed and the round) and dealt
             out in turn, so each network gets an equal, disjoint, random quarter. The
             assignment is fixed: later DAgger rounds keep the same quarter per network.
    seat:    network k gets the decisions made in seat k (shares follow seat counts)."""
    if split == "seat":
        return data["agent"].astype(np.int64)
    n = len(data["label"])
    shard = np.empty(n, dtype=np.int64)
    shard[np.random.default_rng([seed, rnd]).permutation(n)] = np.arange(n) % N_AGENTS
    return shard


def train_round(net, data, args, log, rnd, gen):
    """Cross-entropy on the bot's move. Network k trains on the decisions in shard k
    (data["shard"]); games with id % 10 == 0 are held out for validation (with --split
    shuffle every network is validated on all held-out decisions, so accuracies compare)."""
    val_games = data["game"] % 10 == 0
    train_idx = [np.flatnonzero((data["shard"] == k) & ~val_games) for k in range(N_AGENTS)]
    if args.split == "shuffle":
        val_idx = [np.flatnonzero(val_games)] * N_AGENTS
    else:
        val_idx = [np.flatnonzero((data["shard"] == k) & val_games) for k in range(N_AGENTS)]
    obs = torch.from_numpy(data["obs"])
    mask = torch.from_numpy(data["mask"])
    label = torch.from_numpy(data["label"].astype(np.int64))
    optim = torch.optim.Adam(net.parameters(), lr=args.lr)
    steps = max(len(i) for i in train_idx) // args.batch

    def batch(idx_per_agent, rows):
        """[B, 4, ...] tensors; column k holds rows of agent k (rows[k] are indices into idx_per_agent[k])."""
        sel = torch.stack([torch.as_tensor(idx_per_agent[k][rows[k]]) for k in range(N_AGENTS)], 1)  # [B, 4]
        return obs[sel].float(), mask[sel], label[sel]

    def evaluate():
        net.eval()
        accs, losses = [], []
        with torch.no_grad():
            for k in range(N_AGENTS):
                idx = torch.as_tensor(val_idx[k])
                if len(idx) == 0:
                    accs.append(float("nan")); losses.append(float("nan")); continue
                x = torch.zeros(len(idx), N_AGENTS, obs.shape[1])
                x[:, k] = obs[idx].float()
                logits = net(x)[:, k].masked_fill(~mask[idx], -1e9)
                losses.append(float(torch.nn.functional.cross_entropy(logits, label[idx])))
                accs.append(float((logits.argmax(-1) == label[idx]).float().mean()))
        net.train()
        return accs, losses

    for epoch in range(args.epochs):
        perms = [torch.randperm(len(i), generator=gen) for i in train_idx]
        total = 0.0
        for s in range(steps):
            rows = [p[torch.arange(s * args.batch, (s + 1) * args.batch) % len(p)] for p in perms]
            x, m, y = batch(train_idx, rows)
            logits = net(x).masked_fill(~m, -1e9)                            # [B, 4, A]
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
            total += float(loss.detach())
        accs, vlosses = evaluate()
        rec = {"round": rnd, "epoch": epoch, "train_loss": total / max(1, steps), "val_loss": vlosses,
               "val_acc": accs, "train_size": [len(i) for i in train_idx]}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"  round {rnd} epoch {epoch}: train loss {rec['train_loss']:.3f}, "
              f"val acc {[round(a, 3) for a in accs]}", flush=True)


def main(args):
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    gen = torch.Generator().manual_seed(args.seed)
    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    # rq2_eval.py reads these keys; "frames" = 0 because no RL frames were used
    (out / "args.json").write_text(json.dumps({**vars(args), "exchange": "imitation", "frames": 0}, indent=1))
    core = CatanCore(make_config(args.trading))
    net = make_net(core)
    torch.save({"iteration": -1, "frames": 0, "policy": net.state_dict()}, out / "iter_before_training.pt")
    log = open(out / "log.jsonl", "a")

    datasets, game_id = [], 0
    for rnd in range(args.dagger_rounds + 1):
        data_file = out / "data" / f"round_{rnd}.npz"
        if data_file.exists():                  # resume: reuse collected data
            print(f"round {rnd}: loading {data_file}")
            data = {k: v for k, v in np.load(data_file).items() if k != "shard"}
            game_id = int(data["game"].max()) + 1
        else:
            n = args.games if rnd == 0 else args.dagger_games
            ckpt = None if rnd == 0 else str(out / f"iter_{rnd - 1:04d}.pt")
            print(f"round {rnd}: {'value bots play' if rnd == 0 else 'networks play, value bot labels'}, {n} games")
            tasks = [(game_id + g, args.seed * 1_000_003 + game_id + g, args.trading, ckpt, args.beta) for g in range(n)]
            game_id += n
            data, stats = collect(tasks, args.workers)
            np.savez(data_file, **data)
            log.write(json.dumps({"round": rnd, "collect": stats}) + "\n"); log.flush()
            print(f"  collected {stats}")
        data["shard"] = assign_shards(data, args.split, args.seed, rnd)
        datasets.append(data)
        merged = {k: np.concatenate([d[k] for d in datasets]) for k in datasets[0]}
        train_round(net, merged, args, log, rnd, gen)
        torch.save({"iteration": rnd, "frames": 0, "policy": net.state_dict(), "imitation_round": rnd},
                   out / f"iter_{rnd:04d}.pt")
    log.close()
    print(f"done: final policy {out / f'iter_{args.dagger_rounds:04d}.pt'}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", type=int, default=2000, help="round 0: value-bot games to clone")
    p.add_argument("--dagger-rounds", type=int, default=2)
    p.add_argument("--dagger-games", type=int, default=300, help="games per DAgger round")
    p.add_argument("--beta", type=float, default=0.5, help="DAgger: probability the bot's move is played")
    p.add_argument("--epochs", type=int, default=10, help="training epochs per round")
    p.add_argument("--batch", type=int, default=512, help="decisions per agent per step")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--split", choices=["shuffle", "seat"], default="shuffle",
                   help="how decisions are divided among the 4 networks: shuffled into equal random "
                        "quarters, or by the seat that made them")
    p.add_argument("--trading", action=argparse.BooleanOptionalAction, default=True,
                   help="must match the RL runs the policy will initialise")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main(parse_args())
