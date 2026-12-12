"""Teach the four policies to copy a Catanatron bot (the value bot by default), then continue with PPO.

    python train_imitation_learning.py --no-trading --ckpt-dir checkpoints/imitate_value_notrade_s0
    python train.py --bots value --no-trading --resume checkpoints/imitate_value_notrade_s0/iter_0029.pt ...

Each round plays new games and trains on the games of the last few rounds:
  * Policy: predict the bot's move in every position. Network k only learns from seat k's positions.
  * Critic: predict the discounted rewards that followed, so PPO starts with a trained critic. Use the same
    reward weights here as in train.py. Gamma counts an agent's own moves, as in train.py --own-move-decay.
In the first third of the rounds bots play every move (not with --resume). After that, in --learner-games of the games the policies
play and the bot only says what it would have done, so policies also learn what to do after their own mistakes.

With --trading the networks fit train.py --trading, but no offers are made: the bots never offer and always refuse,
so copying them would teach agents not to trade. Offers and answers are left for PPO to learn.

With --setup-weight w, the starting placements (settlements and roads before the first roll) count w times as much
in the policy loss: they are a small share of all moves but decide which resources a player gets all game.

Each round prints how often the policies' top choice matched the bot on that round's new games, before training on
them. Moves with only one legal choice don't count.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torchrl.modules import MultiAgentMLP

from catan_env import BOTS, CatanConfig, CatanCore, SpotHead
from rewardfn import make_reward_fn


def make_net(core, n_outputs, share_params):  # must match the networks in train.py
    return MultiAgentMLP(
        n_agent_inputs=core.obs_dim,
        n_agent_outputs=n_outputs,
        n_agents=core.n_agents,
        centralised=False,
        share_params=share_params,
        depth=2,
        num_cells=256,
        activation_class=torch.nn.Tanh,
    )


def returns_per_move(rewards, moves, gamma):
    """Discounted reward after each of one agent's moves. `rewards` has one entry per step of the game, `moves` are
    the steps where this agent moved. Gamma applies once per own move."""
    out, after = np.zeros(len(moves), dtype=np.float32), 0.0
    for k in reversed(range(len(moves))):
        stop = moves[k + 1] if k + 1 < len(moves) else len(rewards)
        after = rewards[moves[k]] + gamma * (rewards[moves[k] + 1:stop].sum() + after)
        out[k] = after
    return out


@torch.no_grad()
def play_game(core, seed, teacher, policy_net, learner_plays, gamma, setup_weight=1.0):
    """One game. Returns, per seat, (obs, mask, bot's move, return, loss weight) arrays with one row per move of that
    seat. The loss weight is setup_weight for starting placements and 1 otherwise."""
    bots = [BOTS[teacher](c) for c in core.colors]
    game = core.new_game(seed)
    rows, moves, rewards = [[] for _ in bots], [[] for _ in bots], []
    while not core.is_over(game):
        agent = core.current_agent(game)
        obs, mask = core.observation(game, agent), core.legal_action_mask(game, agent)
        label = core.action_to_index(game, bots[agent].decide(game, game.playable_actions))
        action = label
        if learner_plays and mask.sum() > 1:
            x = torch.zeros(core.n_agents, core.obs_dim)
            x[agent] = torch.as_tensor(obs)
            logits = policy_net(x)[agent].masked_fill(~torch.as_tensor(mask), float("-inf"))
            action = int(torch.distributions.Categorical(logits=logits).sample())
        weight = setup_weight if game.state.is_initial_build_phase else 1.0
        rows[agent].append((obs.astype(np.float16), mask, label, weight))  # float16 halves the memory
        moves[agent].append(len(rewards))
        core.apply(game, agent, action)
        rewards.append(core.rewards(game))
    rewards = np.stack(rewards)
    return [(np.stack([r[0] for r in rows[i]]), np.stack([r[1] for r in rows[i]]),
             np.array([r[2] for r in rows[i]]), returns_per_move(rewards[:, i], moves[i], gamma),
             np.array([r[3] for r in rows[i]], dtype=np.float32))
            for i in range(core.n_agents)]


def join(games):
    """Per seat: the games' arrays joined into (obs, mask, label, return, weight) tensors."""
    return [[torch.from_numpy(np.concatenate([g[i][k] for g in games])) for k in range(5)]
            for i in range(len(games[0]))]


def batch(data, rows):
    """Row numbers per seat -> obs [B, n, D], mask [B, n, A], label [B, n], return [B, n, 1], weight [B, n]."""
    obs, mask, label, ret, weight = (torch.stack([seat[k][r] for seat, r in zip(data, rows)], 1) for k in range(5))
    return obs.float(), mask, label, ret.unsqueeze(-1), weight


@torch.no_grad()
def agreement(policy_net, data):
    """Share of real choices where the policy's most likely move is the bot's move."""
    right = total = 0
    n = min(len(seat[2]) for seat in data)
    for rows in torch.arange(n).split(1000):
        obs, mask, label, _, _ = batch(data, [rows] * len(data))
        choice = mask.sum(-1) > 1
        top = policy_net(obs).masked_fill(~mask, float("-inf")).argmax(-1)
        right += int(((top == label) & choice).sum())
        total += int(choice.sum())
    return right / max(total, 1)


def train(rounds=30, games=100, keep=5, epochs=2, batch_size=256, lr=1e-3, gamma=0.999, teacher="value",
          learner_games=0.5, trading=True, spot_features=False, spot_head=False, need_features=False, reward="simple", trade_weight=0.0,
          production_weight=0.0, diversity_weight=0.0, seed=0, ckpt_dir="checkpoints/imitation", resume=None,
          setup_weight=1.0):
    torch.manual_seed(seed)  # network weights and minibatches
    rng = np.random.default_rng(seed)  # game seeds
    extra = {"production_weight": production_weight, "diversity_weight": diversity_weight}
    extra = {k: v for k, v in extra.items() if v}  # "simple" only
    core = CatanCore(CatanConfig(num_players=4, map_type="BASE", vps_to_win=8, trading=trading, max_offers_per_turn=0,
                                 spot_features=spot_features, need_features=need_features),
                     reward_fn=make_reward_fn(reward, trade_weight=trade_weight, **extra))
    policy_net = make_net(core, core.n_actions, share_params=False)
    if spot_head:  # needs spot_features
        policy_net = SpotHead(policy_net, core)
    critic_net = make_net(core, 1, share_params=True)
    if resume:  # continue an earlier imitation run (same settings); policies then play from the first round
        ckpt = torch.load(resume, weights_only=False)
        policy_net.load_state_dict(ckpt["policy"])
        critic_net.load_state_dict(ckpt["critic"])
    optim = torch.optim.Adam([*policy_net.parameters(), *critic_net.parameters()], lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lambda i: 1 - i / rounds)
    os.makedirs(ckpt_dir, exist_ok=True)

    recent = []  # the last `keep` rounds of games
    for r in range(rounds):
        share = learner_games if resume or r >= rounds / 3 else 0.0
        new = [play_game(core, int(rng.integers(2**31)), teacher, policy_net, rng.random() < share, gamma, setup_weight)
               for _ in range(games)]
        agree = agreement(policy_net, join(new))
        recent = (recent + [new])[-keep:]
        data = join([g for games_of_round in recent for g in games_of_round])

        policy_losses, critic_losses = [], []
        n = min(len(seat[2]) for seat in data)
        for _ in range(epochs):
            orders = [torch.randperm(len(seat[2]))[:n].split(batch_size) for seat in data]
            for rows in zip(*orders):
                obs, mask, label, ret, weight = batch(data, rows)
                logits = policy_net(obs).masked_fill(~mask, float("-inf"))
                choice = mask.sum(-1) > 1  # forced moves teach the policy nothing
                if setup_weight == 1.0:
                    policy_loss = F.cross_entropy(logits[choice], label[choice])
                else:  # weighted mean: starting placements count setup_weight times
                    w = weight[choice]
                    policy_loss = (F.cross_entropy(logits[choice], label[choice], reduction="none") * w).sum() / w.sum()
                critic_loss = F.smooth_l1_loss(critic_net(obs), ret)
                optim.zero_grad()
                (policy_loss + critic_loss).backward()
                torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
                torch.nn.utils.clip_grad_norm_(critic_net.parameters(), 1.0)
                optim.step()
                policy_losses.append(policy_loss.item())
                critic_losses.append(critic_loss.item())
        scheduler.step()
        print(f"round {r}: agrees with {teacher} {agree:.1%} on new games, policy loss {np.mean(policy_losses):.3f}, "
              f"critic loss {np.mean(critic_losses):.4f}", flush=True)

        if (r + 1) % 10 == 0 or r == rounds - 1:
            torch.save({
                "iteration": r,
                "policy": policy_net.state_dict(),
                "critic": critic_net.state_dict(),
                "teacher": teacher,
                "learner_games": learner_games,
                "reward": reward,
                "trade_weight": trade_weight,
                "production_weight": production_weight,
                "diversity_weight": diversity_weight,
                "trading": trading,
                "spot_features": spot_features,
                "spot_head": spot_head,
                "need_features": need_features,
                "resume": resume,
                "setup_weight": setup_weight,
            }, f"{ckpt_dir}/iter_{r:04d}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--games", type=int, default=100, help="new games per round")
    p.add_argument("--keep", type=int, default=5, help="train on the games of this many recent rounds")
    p.add_argument("--epochs", type=int, default=2, help="passes over those games per round")
    p.add_argument("--lr", type=float, default=1e-3, help="falls linearly to 0")
    p.add_argument("--teacher", default="value", choices=sorted(BOTS))
    p.add_argument("--learner-games", type=float, default=0.5, help="share of games the policies play; 0 = only bots play")
    p.add_argument("--trading", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--spot-features", action="store_true", help="agents see what each spot produces")
    p.add_argument("--spot-head", action="store_true", help="score each settlement spot with one shared network; "
                   "needs --spot-features")
    p.add_argument("--need-features", action="store_true", help="agents see their production and what they lack")
    p.add_argument("--reward", default="simple", choices=["simple", "initial", "value"])
    p.add_argument("--trade-weight", type=float, default=0.0)
    p.add_argument("--production-weight", type=float, default=0.0)
    p.add_argument("--diversity-weight", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-dir", default="checkpoints/imitation")
    p.add_argument("--setup-weight", type=float, default=1.0,
                   help="weight of starting placements (before the first roll) in the policy loss")
    p.add_argument("--resume", help="imitation checkpoint to continue from (same settings); the learning rate "
                   "starts again at --lr")
    train(**vars(p.parse_args()))
