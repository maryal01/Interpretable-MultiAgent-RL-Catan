"""RQ2 with a bot curriculum: the 4 learning agents train against Catanatron bots
(ending with value bots) instead of only against each other, optionally with the
utility-based trade reward.

Same IPPO setup and the same --exchange strategies as train_rq2.py (none, shared,
blend, distill, interleave; the code is imported from there). The difference is who
sits at the table:

  * Each game, `n_bots` of the 4 seats are played by a Catanatron bot and the rest by
    their own agent's network. Which seats are bots is drawn at random every game, so
    all 4 agents keep getting experience. Bots move inside env.step, so the collected
    frames are learner decisions only; rewards earned during the bots' moves (VP
    changes, the end-of-game win/loss) are added to the learners' next frame.
  * The curriculum is a list of stages "bot:count", easiest first, e.g. the default
        random:2,value:1,value:2,value:3
    i.e. two learners + two random bots, then one value bot, two, finally three
    (one learner alone against three value bots). "value:0" is a pure self-play stage.
  * --advance winrate (default): move to the next stage when the learners' win rate
    against the bots, over the last --window iterations, reaches --threshold
    (chance is 0.25), but not before --min-stage-iters and at the latest after
    --max-stage-iters. --advance fixed: exactly --max-stage-iters per stage.
    The last stage lasts until --iters is reached. A stage change applies from the
    next game on (games in progress finish with their old opponents).

Rewards: --reward simple (as in train_rq2.py) or --reward simple_trade (rewardfn.py:
TradeUtilityReward, simple + --trade-weight x hand-utility gain of every completed
trade, both sides). Use --trading for the trade reward to matter.

Trading caveat: Catanatron's value bot always rejects trade offers, and no bot ever
makes one. So against value bots trades can only complete between two learners, and
in a "value:3" stage (one learner) no trade can complete at all. Random and weighted
bots accept about half the offers they can.

Logged every iteration to <out>/log.jsonl: everything train_rq2.py logs, plus
  stage, bot, n_bots             the curriculum stage this iteration
  learner_games, learner_wins    per agent: games it played as a learner / won
  win_rate_vs_bots               learner wins / learner seat-games this iteration
  bot_wins, truncated            games won by a bot / that hit the turn limit
  offers, trades                 offers made / trades completed by learners
Stage changes also go to <out>/curriculum.jsonl.

Checkpoints are in train_rq2.py's format, so the usual tools work, e.g.
    python rq2_eval.py eval results/rq2_curriculum/trade/runs/* --opponent value --csv ...
run_rq2_curriculum.sh runs the experiment grid.

    python train_rq2_curriculum.py --exchange none --trading --reward simple_trade \\
        --seed 0 --out results/rq2_curriculum/trade/runs/none_s0

Starting from imitation learning (imitate.py): --init <checkpoint> loads the policy
(agent 0's network for --exchange shared); --critic-warmup N trains only the critic for
the first N iterations; --bc-anchor c adds c * KL(imitation policy || policy) over
non-trade moves, decaying linearly to 0 over --bc-anchor-iters iterations. Exchanges
(blend / distill) are skipped during the warm-up.

Run with PYTHONHASHSEED=0 for reproducible games.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import deque

import numpy as np
import torch
from tensordict.nn import TensorDictModule, set_composite_lp_aggregate
from torchrl.collectors import Collector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import RewardSum, TransformedEnv
from torchrl.modules import MaskedCategorical, MultiAgentMLP, ProbabilisticActor
from torchrl.objectives import ClipPPOLoss, ValueEstimators
from tqdm import tqdm

from catan_env import CatanConfig, CatanEnv
from catanatron.models.enums import ActionType
from evaluate import BOTS
from rewardfn import make_reward_fn
from train_rq2 import (ACTIVE, MASK, OBS, active_states, apply_common_update, blend_toward,
                       distill_toward, export_policy, interleave_phase, interleave_weights,
                       js_diversity, param_distance, snapshot)


# ------------------------------------------------------------------ curriculum
def parse_curriculum(spec: str, n_players: int = 4) -> list[tuple[str, int]]:
    stages = []
    for part in spec.split(","):
        bot, _, count = part.strip().partition(":")
        if bot not in BOTS:
            raise ValueError(f"unknown bot {bot!r} in curriculum; choose from {sorted(BOTS)}")
        if bot == "alphabeta":
            raise ValueError("alphabeta cannot answer trade offers and is too slow for training")
        n = int(count)
        if not 0 <= n < n_players:
            raise ValueError(f"{part!r}: bot count must be 0..{n_players - 1} (at least one learner)")
        stages.append((bot, n))
    if not stages:
        raise ValueError("empty curriculum")
    return stages


class Curriculum:
    """Decides the current stage from the learners' recent win rate against the bots."""

    def __init__(self, stages, advance, threshold, min_iters, max_iters, window):
        self.stages, self.advance = stages, advance
        self.threshold, self.min_iters, self.max_iters = threshold, min_iters, max_iters
        self.stage, self.iters_in_stage = 0, 0
        self.recent = deque(maxlen=window)       # (learner wins, learner seat-games) per iteration

    @property
    def current(self):
        return self.stages[self.stage]

    def window_win_rate(self):
        games = sum(g for _, g in self.recent)
        return sum(w for w, _ in self.recent) / games if games else float("nan")

    def update(self, wins: int, games: int):
        """Record one iteration; return a description of the stage change, or None."""
        self.recent.append((wins, games))
        self.iters_in_stage += 1
        if self.stage == len(self.stages) - 1:
            return None
        rate = self.window_win_rate()
        if self.advance == "fixed":
            go, why = self.iters_in_stage >= self.max_iters, "fixed"
        elif self.iters_in_stage >= self.max_iters:
            go, why = True, "max_iters"
        else:
            go = (self.iters_in_stage >= self.min_iters and len(self.recent) == self.recent.maxlen
                  and rate >= self.threshold)
            why = "threshold"
        if not go:
            return None
        change = {"from": self.stages[self.stage], "to": self.stages[self.stage + 1], "reason": why,
                  "iters_in_stage": self.iters_in_stage, "window_win_rate": rate}
        self.stage += 1
        self.iters_in_stage = 0
        self.recent.clear()                      # the next stage starts measuring from scratch
        return change


# ------------------------------------------------------------------ environment
class BotCurriculumEnv(CatanEnv):
    """CatanEnv in which some seats are Catanatron bots that play inside step().

    Bot seats are never active, so their (unused) networks get no loss; learner
    rewards from the bots' moves are summed into the next learner frame. Finished
    games are appended to self.finished for the training loop to read."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bot_name, self.n_bots = "random", 0
        self.bots: dict[int, object] = {}        # seat -> bot player, for the current game
        self.finished: list[dict] = []

    def set_opponents(self, bot_name: str, n_bots: int):
        """Takes effect at the next reset (the game in progress keeps its opponents)."""
        self.bot_name, self.n_bots = bot_name, n_bots

    def _run_bots(self) -> np.ndarray:
        """Play bot moves until a learner must act or the game ends; return summed rewards."""
        core, game = self.core, self.game
        total = np.zeros(core.n_agents, dtype=np.float32)
        while not core.is_over(game) and core.current_agent(game) in self.bots:
            bot = self.bots[core.current_agent(game)]
            action = bot.decide(game, game.playable_actions)
            for observer in (self.stats, self.trade_stats):
                observer.step(game, action)
            game.execute(action)
            core.skip_forced_rejects(game)
            total += core.rewards(game)
        return total

    def _record_game(self):
        winner = self.game.winning_color()
        trade = self.last_episode_trade_stats
        learners = [i for i in range(self.core.n_agents) if i not in self.bots]
        self.finished.append({
            "learners": learners,
            "winner": None if winner is None else self.core.colors.index(winner),
            "offers": sum(trade.get(self.core.colors[i].value, {}).get("offers", 0) for i in learners),
            # completed-trade sides held by learners: a learner-learner trade counts 2, learner-bot 1
            "trades": sum(trade.get(self.core.colors[i].value, {}).get("trades", 0) for i in learners),
        })

    def _reset(self, tensordict=None, **kwargs):
        out = super()._reset(tensordict, **kwargs)
        seats = self._rng.permutation(self.core.n_agents)[: self.n_bots]
        self.bots = {int(s): BOTS[self.bot_name](self.core.colors[s]) for s in seats}
        if self.bots:
            self._run_bots()   # bots who move first (placement); their rewards are not training signal
            terminated, truncated = self.core.status(self.game)
            out = self._observe(terminated, truncated)
        return out

    def _step(self, tensordict):
        core = self.core
        agent = core.current_agent(self.game)
        core.apply(self.game, agent, int(tensordict.get(("agents", "action"))[agent]),
                   observers=(self.stats, self.trade_stats))
        rewards = core.rewards(self.game) + self._run_bots()
        terminated, truncated = core.status(self.game)
        if terminated or truncated:
            self.last_episode_stats = self.stats.summary()
            self.last_episode_trade_stats = self.trade_stats.summary()
            self._record_game()
        out = self._observe(terminated, truncated)
        out.set(("agents", "reward"), torch.from_numpy(rewards).unsqueeze(-1).to(self.device))
        return out


def anchor_kl(net, anchor, sub, trade_actions):
    """KL(pi_anchor || pi) on the minibatch's decisions, over non-trade legal moves only.

    The imitation policy never learned to trade (the value bot doesn't), so trade moves
    are left out: the anchor keeps the agents' play close to the bot's early in RL
    without discouraging trading. Returns None if the minibatch has no such decision."""
    obs, legal, who = active_states(sub)
    legal = legal & ~trade_actions
    keep = legal.sum(-1) > 1
    if not keep.any():
        return None
    obs, legal, who = obs[keep], legal[keep], who[keep]
    rows = torch.arange(obs.shape[0])
    x = torch.zeros(obs.shape[0], net.n_agents, obs.shape[1])
    x[rows, who] = obs                       # network k only reads slot k
    logp = torch.log_softmax(net(x)[rows, who].masked_fill(~legal, -1e9), -1)
    with torch.no_grad():
        logq = torch.log_softmax(anchor(x)[rows, who].masked_fill(~legal, -1e9), -1)
    return (logq.exp() * (logq - logp)).masked_fill(~legal, 0).sum(-1).mean()


def summarise_games(games: list[dict], n_agents: int) -> dict:
    learner_games = np.zeros(n_agents, dtype=int)
    learner_wins = np.zeros(n_agents, dtype=int)
    bot_wins = truncated = offers = trades = 0
    for g in games:
        learner_games[g["learners"]] += 1
        if g["winner"] is None:
            truncated += 1
        elif g["winner"] in g["learners"]:
            learner_wins[g["winner"]] += 1
        else:
            bot_wins += 1
        offers += g["offers"]
        trades += g["trades"]
    seat_games = int(learner_games.sum())
    return {"games": len(games), "learner_games": learner_games.tolist(), "learner_wins": learner_wins.tolist(),
            "win_rate_vs_bots": float(learner_wins.sum() / seat_games) if seat_games else None,
            "bot_wins": bot_wins, "truncated": truncated, "offers": offers, "trades": trades,
            "_wins": torch.as_tensor(learner_wins), "_seat_games": seat_games}


# ------------------------------------------------------------------ training
def train(args):
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    gen = torch.Generator().manual_seed(args.seed)
    device = torch.device("cpu")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    num_epochs, minibatch_size, lr, max_grad_norm = 10, min(400, args.frames), 3e-4, 1.0
    clip_epsilon, gamma, lmbda, entropy_eps = 0.2, 0.999, 0.9, 0.01
    set_composite_lp_aggregate(False).set()

    reward_kwargs = {}
    if args.reward == "simple_trade":
        reward_kwargs = {"trade_weight": args.trade_weight, "seven_penalty": args.seven_penalty}
    base_env = BotCurriculumEnv(CatanConfig(num_players=4, map_type="BASE", vps_to_win=8, trading=args.trading),
                                seed=args.seed, device=device, reward_fn=make_reward_fn(args.reward, **reward_kwargs))
    stages = parse_curriculum(args.curriculum, base_env.core.n_agents)
    curriculum = Curriculum(stages, args.advance, args.threshold, args.min_stage_iters,
                            args.max_stage_iters, args.window)
    base_env.set_opponents(*curriculum.current)
    env = TransformedEnv(base_env, RewardSum(in_keys=[base_env.reward_key],
                                             out_keys=[("agents", "episode_reward")]))
    n_agents = base_env.core.n_agents
    n_obs = env.observation_spec[OBS].shape[-1]
    n_actions = env.full_action_spec[env.action_key].space.n
    shared = args.exchange == "shared"

    policy_net = MultiAgentMLP(n_agent_inputs=n_obs, n_agent_outputs=n_actions, n_agents=n_agents,
                               centralised=False, share_params=shared, device=device, depth=2,
                               num_cells=256, activation_class=torch.nn.Tanh)
    policy = ProbabilisticActor(
        module=TensorDictModule(policy_net, in_keys=[OBS], out_keys=[("agents", "logits")]),
        in_keys={"logits": ("agents", "logits"), "mask": MASK},
        out_keys=[env.action_key], distribution_class=MaskedCategorical, return_log_prob=True)
    critic_net = MultiAgentMLP(n_agent_inputs=n_obs, n_agent_outputs=1, n_agents=n_agents,
                               centralised=False, share_params=True, device=device, depth=2,
                               num_cells=256, activation_class=torch.nn.Tanh)
    critic = TensorDictModule(critic_net, in_keys=[OBS], out_keys=[("agents", "state_value")])

    # ---- start from an imitation-learned policy (imitate.py), optionally anchored to it
    anchor_net = None
    if args.init:
        sd = torch.load(args.init, map_location="cpu")["policy"]
        if shared:   # one network: take agent 0's (imitate.py trains one per agent)
            sd = {k: v[0] for k, v in sd.items()}
        try:
            policy_net.load_state_dict(sd)
        except (RuntimeError, ValueError) as e:
            raise SystemExit(f"{args.init} does not fit this policy; was it made with the same --trading?") from e
        if args.bc_anchor > 0:
            anchor_net = copy.deepcopy(policy_net).requires_grad_(False)
    trade_types = {ActionType.OFFER_TRADE, ActionType.ACCEPT_TRADE, ActionType.REJECT_TRADE,
                   ActionType.CANCEL_TRADE, ActionType.CONFIRM_TRADE}
    trade_actions = torch.tensor([t in trade_types for t, _ in base_env.core.action_table])
    policy_params = list(policy_net.parameters())

    collector = Collector(env, policy, device=device, storing_device=device, frames_per_batch=args.frames,
                          total_frames=args.frames * args.iters, auto_register_policy_transforms=True)
    replay_buffer = ReplayBuffer(storage=LazyTensorStorage(args.frames, device=device),
                                 sampler=SamplerWithoutReplacement(), batch_size=minibatch_size)
    loss_module = ClipPPOLoss(actor_network=policy, critic_network=critic, clip_epsilon=clip_epsilon,
                              entropy_coeff=entropy_eps, normalize_advantage=False)
    loss_module.set_keys(reward=env.reward_key, action=env.action_key, value=("agents", "state_value"),
                         done=("agents", "done"), terminated=("agents", "terminated"))
    loss_module.loss_mask_key = ACTIVE
    loss_module.make_value_estimator(ValueEstimators.GAE, gamma=gamma, lmbda=lmbda)
    GAE = loss_module.value_estimator
    optim = torch.optim.Adam(loss_module.parameters(), lr)

    def save(i, final=False):
        ckpt = {"iteration": i, "frames": (i + 1) * args.frames, "args": vars(args),
                "policy": export_policy(policy_net, shared, n_agents), "critic": critic_net.state_dict(),
                "curriculum_stage": curriculum.stage}
        if final:
            ckpt["optimizer"] = optim.state_dict()
        torch.save(ckpt, os.path.join(args.out, f"iter_{i:04d}.pt") if i >= 0
                   else os.path.join(args.out, "iter_before_training.pt"))

    save(-1)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    clog = open(os.path.join(args.out, "curriculum.jsonl"), "a")
    clog.write(json.dumps({"iter": 0, "stage": 0, "to": curriculum.current, "reason": "start"}) + "\n")
    clog.flush()
    window_wins = torch.zeros(n_agents, dtype=torch.long)
    central_weights = None
    pbar = tqdm(total=args.iters)
    for i, data in enumerate(collector):
        t0 = time.time()
        stage, (bot, n_bots) = curriculum.stage, curriculum.current
        games = summarise_games(base_env.finished, n_agents)
        base_env.finished.clear()
        wins = games.pop("_wins")
        seat_games = games.pop("_seat_games")
        done = data.get(("next", "agents", "done"))
        ep_rew = data.get(("next", "agents", "episode_reward"))[done]
        exchange, distill_kl = None, None

        phase = None
        if args.exchange == "interleave":
            phase = interleave_phase(i, args.central_iters, args.decentral_iters)
            if phase == "central" and central_weights is None:
                central_weights = interleave_weights(window_wins, args.central_weighting)
                exchange = {"central_weights": [round(float(w), 3) for w in central_weights],
                            "window_wins": window_wins.tolist()}
                window_wins.zero_()
            elif phase == "decentral":
                central_weights = None
        if phase != "central":
            window_wins += wins

        # ---- PPO update (as in train_rq2.py), plus with --init: critic-only warm-up
        # iterations and a decaying KL anchor to the imitation policy
        warmup = i < args.critic_warmup
        anchor_coef = 0.0
        if anchor_net is not None and not warmup:
            anchor_coef = args.bc_anchor * max(0.0, 1.0 - (i - args.critic_warmup) / args.bc_anchor_iters)
        anchor_kls = []
        with torch.no_grad():
            GAE(data, params=loss_module.critic_network_params,
                target_params=loss_module.target_critic_network_params)
        replay_buffer.extend(data.reshape(-1))
        stats = []
        for _ in range(num_epochs):
            for _ in range(args.frames // minibatch_size):
                sub = replay_buffer.sample()
                lv = loss_module(sub)
                loss = lv["loss_objective"] + lv["loss_critic"] + lv["loss_entropy"]
                if anchor_coef > 0:
                    kl = anchor_kl(policy_net, anchor_net, sub, trade_actions)
                    if kl is not None:
                        loss = loss + anchor_coef * kl
                        anchor_kls.append(float(kl.detach()))
                loss.backward()
                if warmup:                                 # train the critic only
                    for p in policy_params:
                        p.grad = None
                torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_grad_norm)
                before = snapshot(policy_net) if phase == "central" else None
                optim.step()
                if before is not None:
                    apply_common_update(policy_net, before, central_weights)
                optim.zero_grad()
                stats.append([float(lv[k]) for k in ("loss_objective", "loss_critic", "loss_entropy")])

        # ---- periodic exchange toward the best agent (most wins against the bots)
        if (args.exchange in ("blend", "distill") and not warmup and (i + 1) % args.every == 0
                and window_wins.sum() > 0):
            top = (window_wins == window_wins.max()).nonzero().squeeze(-1)
            best = int(top[torch.randint(len(top), (1,), generator=gen)])
            if args.exchange == "blend":
                blend_toward(policy_net, best, args.alpha)
            else:
                steps = args.distill_epochs * (args.frames // minibatch_size)
                distill_kl = distill_toward(policy_net, best, replay_buffer, optim, steps, args.beta, max_grad_norm)
            exchange = {"best": best, "window_wins": window_wins.tolist()}
            window_wins.zero_()
        collector.update_policy_weights_()

        # ---- curriculum
        change = curriculum.update(int(wins.sum()), seat_games)
        if change:
            base_env.set_opponents(*curriculum.current)
            clog.write(json.dumps({"iter": i + 1, "stage": curriculum.stage, **change}) + "\n")
            clog.flush()

        # ---- logging
        obs, legal, _ = active_states(data, max_frames=2048, generator=gen)
        mean_stats = [sum(s) / len(stats) for s in zip(*stats)]
        record = {
            "iter": i, "frames": (i + 1) * args.frames, "stage": stage, "bot": bot, "n_bots": n_bots,
            "wins": wins.tolist(), **games,
            "frames_per_game": args.frames / games["games"] if games["games"] else float("nan"),
            "episode_reward": float(ep_rew.mean()) if ep_rew.numel() else None,
            "js_diversity": js_diversity(policy_net, obs, legal),
            "param_dist": param_distance(policy_net, shared),
            "loss_objective": mean_stats[0], "loss_critic": mean_stats[1], "loss_entropy": mean_stats[2],
            "phase": phase, "exchange": exchange, "distill_kl": distill_kl, "curriculum_change": change,
            "critic_warmup": warmup, "anchor_coef": anchor_coef,
            "anchor_kl": sum(anchor_kls) / len(anchor_kls) if anchor_kls else None,
            "update_seconds": time.time() - t0,
        }
        log.write(json.dumps(record) + "\n")
        log.flush()
        wr = record["win_rate_vs_bots"]
        pbar.set_description(f"{bot}:{n_bots} win={wr if wr is None else round(wr, 2)} "
                             f"games={games['games']} trades={games['trades']}" + (f" {phase}" if phase else ""))
        pbar.update()

        if i % args.save_every == 0 or i == args.iters - 1:
            save(i, final=i == args.iters - 1)
    log.close()
    clog.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # curriculum
    p.add_argument("--curriculum", default="random:2,value:1,value:2,value:3",
                   help="comma-separated stages bot:count, easiest first")
    p.add_argument("--advance", choices=["winrate", "fixed"], default="winrate")
    p.add_argument("--threshold", type=float, default=0.30,
                   help="winrate: learner win rate vs bots needed to advance (chance = 0.25)")
    p.add_argument("--window", type=int, default=10, help="winrate: iterations the win rate is measured over")
    p.add_argument("--min-stage-iters", type=int, default=20)
    p.add_argument("--max-stage-iters", type=int, default=100,
                   help="fixed: iterations per stage; winrate: advance anyway after this many")
    # reward
    p.add_argument("--reward", choices=["simple", "simple_trade"], default="simple_trade")
    p.add_argument("--trade-weight", type=float, default=0.05, help="simple_trade: weight of the utility gain")
    p.add_argument("--seven-penalty", type=float, default=0.0,
                   help="simple_trade: utility penalty for holding more than 7 cards")
    # start from imitation learning (imitate.py)
    p.add_argument("--init", default=None, help="checkpoint to start the policy from, e.g. imitate.py's iter_0002.pt")
    p.add_argument("--critic-warmup", type=int, default=0,
                   help="first N iterations update only the critic (use with --init, so early PPO "
                        "updates with an untrained critic do not wreck the imitation policy)")
    p.add_argument("--bc-anchor", type=float, default=0.0,
                   help="with --init: weight of KL(imitation policy || policy) on non-trade moves")
    p.add_argument("--bc-anchor-iters", type=int, default=100,
                   help="the anchor weight decays linearly to 0 over this many iterations after warm-up")
    # exchange (same as train_rq2.py)
    p.add_argument("--exchange", choices=["none", "shared", "blend", "distill", "interleave"], default="none")
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--distill-epochs", type=int, default=2)
    p.add_argument("--central-iters", type=int, default=5)
    p.add_argument("--decentral-iters", type=int, default=15)
    p.add_argument("--central-weighting", choices=["mean", "wins"], default="mean")
    # common
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--frames", type=int, default=6_000)
    p.add_argument("--trading", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    parse_curriculum(args.curriculum)   # fail early on a bad spec
    return args


if __name__ == "__main__":
    train(parse_args())
