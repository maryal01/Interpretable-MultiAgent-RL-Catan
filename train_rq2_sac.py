"""RQ2 with independent discrete SAC (ISAC) instead of IPPO, on the same bot curriculum.

Everything around the learner is shared with train_rq2_curriculum.py: the table
(BotCurriculumEnv: bot seats play inside env.step), the curriculum stages, the rewards
(--reward simple | simple_trade) and the log / checkpoint formats, so rq2_eval.py,
plot_rq2.py and the pilot's comparison table work on SAC runs unchanged.

Algorithm: discrete-action SAC (Christodoulou 2019) with legal-move masking, per agent.
  * actor      pi_k(a | o_k): the same MultiAgentMLP as the PPO policy (2 x 256, tanh),
               so checkpoints load in the evaluation tools.
  * critics    two Q-networks Q_k(o_k, .) giving a value for every action, plus slowly
               tracking target copies (Polyak, --tau).
  * targets    y = r + gamma^(1-d) * sum_a pi(a|o') [min Q_targ(o', a) - alpha_k log pi(a|o')],
               the sum running over the legal moves at o' only.
  * actor loss sum_a pi(a|o) [alpha_k log pi(a|o) - min Q(o, a)]   (exact expectation, no sampling)
  * entropy    alpha_k is tuned per agent so the policy's entropy tracks
               --target-entropy x log(number of legal moves), a per-state target (a fixed
               0.98 log|A| target is far too high when most of the 416 moves are illegal).
  * "independent": agent k has its own actor, critics, alpha and replay buffer and learns
               only from the decisions it made itself (--exchange shared: one network of
               each kind for all four, trained on all their decisions).

Turn-based transitions. A transition of agent k runs from one of k's decisions to its
next decision (or the end of the game). Its reward is everything k was paid in between,
including during other players' and bots' moves. Moves with a single legal option
(rolling the dice, forced discards ...) are not decisions: they are played without the
network and their rewards go into the surrounding transition, which shortens the
bootstrapping chain. gamma is therefore per own decision (default 0.995). Games that hit
the turn limit end the transition as terminal (the reward already pays the truncation
penalty).

Off-policy means data can be reused: every iteration collects --frames env steps
(across --envs games played side by side, one batched forward pass per step) and then
runs --updates gradient steps on --batch transitions per agent from the replay buffers.

Exchange strategies: none (independent), shared (parameter sharing) and interleave
(central phases average every agent's update, for actor and critics; c5/d15 as in
train_rq2.py). blend and distill are not ported.

Starting from imitation learning: --init loads imitate.py's policy into the actors;
--critic-warmup N iterations then train only the critics (the actors and alpha stay
fixed), so the policy is not pushed around by random Q-values. --bc-anchor c adds
c x KL(imitation || actor) on non-trade moves; with --bc-anchor-iters 0 (default) the
weight stays constant, otherwise it decays linearly to 0 (in the PPO run, removing the
anchor completely let the policy collapse).

    python train_rq2_sac.py --exchange none --reward simple_trade --seed 0 \\
        --curriculum random:2,value:1,value:2 --advance fixed --max-stage-iters 50 \\
        --out results/rq2_sac/trade/runs/none_s0

Run with PYTHONHASHSEED=0 for reproducible games.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torchrl.modules import MultiAgentMLP
from tqdm import tqdm

from catan_env import ACTION, ACTION_MASK, ACTIVE, OBS, CatanConfig
from catanatron.models.enums import ActionType
from rewardfn import make_reward_fn
from train_rq2 import apply_common_update, export_policy, interleave_phase, interleave_weights, js_diversity, \
    param_distance, snapshot
from train_rq2_curriculum import BotCurriculumEnv, Curriculum, parse_curriculum, summarise_games

TRADE_TYPES = {ActionType.OFFER_TRADE, ActionType.ACCEPT_TRADE, ActionType.REJECT_TRADE,
               ActionType.CANCEL_TRADE, ActionType.CONFIRM_TRADE}


# ------------------------------------------------------------------ replay buffers
class AgentBuffer:
    """Ring buffer of one agent's transitions. Observations are stored as float16
    (Catanatron's features are small counts and fractions) to halve the memory."""

    def __init__(self, capacity: int, n_obs: int, n_actions: int):
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.obs = torch.zeros(capacity, n_obs, dtype=torch.float16)
        self.next_obs = torch.zeros(capacity, n_obs, dtype=torch.float16)
        self.mask = torch.zeros(capacity, n_actions, dtype=torch.bool)
        self.next_mask = torch.zeros(capacity, n_actions, dtype=torch.bool)
        self.action = torch.zeros(capacity, dtype=torch.long)
        self.reward = torch.zeros(capacity)
        self.done = torch.zeros(capacity)

    def add(self, obs, mask, action, reward, next_obs, next_mask, done):
        i = self.pos
        self.obs[i], self.mask[i], self.action[i] = obs, mask, action
        self.reward[i], self.next_obs[i], self.next_mask[i], self.done[i] = reward, next_obs, next_mask, done
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n: int, gen: torch.Generator):
        idx = torch.randint(self.size, (n,), generator=gen)
        return (self.obs[idx].float(), self.mask[idx], self.action[idx], self.reward[idx],
                self.next_obs[idx].float(), self.next_mask[idx], self.done[idx])


def sample_all(buffers, n, gen):
    """n transitions from every agent's own buffer, stacked to [n, n_agents, ...]: slot k
    holds agent k's data, which is exactly what MultiAgentMLP's network k reads."""
    parts = [b.sample(n, gen) for b in buffers]
    return [torch.stack(x, 1) for x in zip(*parts)]


# ------------------------------------------------------------------ data collection
class TableRunner:
    """Plays --envs games side by side and turns them into per-agent transitions."""

    def __init__(self, envs, actor, buffers, n_agents, gen):
        self.envs, self.actor, self.buffers, self.n, self.gen = envs, actor, buffers, n_agents, gen
        self.tds = [env._reset() for env in envs]
        self.pending = [[None] * n_agents for _ in envs]          # (obs, mask, action) of the open transition
        self.reward_acc = [np.zeros(n_agents, dtype=np.float32) for _ in envs]
        self.decisions = self.forced = 0

    def _close(self, e, k, next_obs, next_mask, done):
        obs, mask, action = self.pending[e][k]
        self.buffers[k].add(obs, mask, action, float(self.reward_acc[e][k]), next_obs, next_mask, done)
        self.pending[e][k] = None
        self.reward_acc[e][k] = 0.0

    @torch.no_grad()
    def collect(self, steps: int):
        done_steps = 0
        while done_steps < steps:
            # ---- who acts where; one batched forward pass for every real decision
            acting, choose = [], []
            for e, td in enumerate(self.tds):
                k = int(td[ACTIVE].nonzero()[0])
                legal = td[ACTION_MASK][k]
                acting.append((k, legal))
                if int(legal.sum()) > 1:
                    choose.append(e)
            actions = {}
            if choose:
                x = torch.zeros(len(choose), self.n, self.tds[0][OBS].shape[-1])
                who = torch.tensor([acting[e][0] for e in choose])
                rows = torch.arange(len(choose))
                x[rows, who] = torch.stack([self.tds[e][OBS][acting[e][0]] for e in choose])
                legal = torch.stack([acting[e][1] for e in choose])
                logits = self.actor(x)[rows, who].masked_fill(~legal, float("-inf"))
                picks = torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen).squeeze(-1)
                actions = dict(zip(choose, picks.tolist()))

            # ---- step every game
            for e, (env, td) in enumerate(zip(self.envs, self.tds)):
                k, legal = acting[e]
                if e in actions:
                    a = actions[e]
                    obs_k, mask_k = td[OBS][k].clone(), legal.clone()
                    if self.pending[e][k] is not None:                  # k's previous decision ends here
                        self._close(e, k, obs_k, mask_k, 0.0)
                    self.pending[e][k] = (obs_k, mask_k, a)
                    self.decisions += 1
                else:
                    a = int(legal.nonzero()[0])                         # forced move, no decision
                    self.forced += 1
                step_in = TensorDict({}, batch_size=[])
                step_in.set(ACTION, torch.full((self.n,), a, dtype=torch.long))
                out = env._step(step_in)
                r = out[("agents", "reward")].squeeze(-1).numpy()
                for j in range(self.n):
                    if self.pending[e][j] is not None:
                        self.reward_acc[e][j] += r[j]
                if bool(out["done"]):
                    all_legal = torch.ones_like(legal)                  # unused (done=1); avoids an empty mask
                    for j in range(self.n):
                        if self.pending[e][j] is not None:
                            self._close(e, j, out[OBS][j].clone(), all_legal, 1.0)
                    out = env._reset()
                self.tds[e] = out
                done_steps += 1
        return done_steps


# ------------------------------------------------------------------ networks
def make_net(n_obs, n_out, n_agents, shared, activation):
    return MultiAgentMLP(n_agent_inputs=n_obs, n_agent_outputs=n_out, n_agents=n_agents, centralised=False,
                         share_params=shared, depth=2, num_cells=256, activation_class=activation)


def masked_policy(actor, obs, mask):
    """(probabilities, log-probabilities with 0 at illegal moves) [B, n, A]."""
    logp = torch.log_softmax(actor(obs).masked_fill(~mask, float("-inf")), -1)
    return logp.exp(), logp.masked_fill(~mask, 0.0)


def polyak(target, source, tau):
    with torch.no_grad():
        for t, s in zip(target.parameters(), source.parameters()):
            t.lerp_(s, tau)


# ------------------------------------------------------------------ training
def train(args):
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    gen = torch.Generator().manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump({**vars(args), "algo": "sac"}, f, indent=1)

    reward_kwargs = {}
    if args.reward == "simple_trade":
        reward_kwargs = {"trade_weight": args.trade_weight, "seven_penalty": args.seven_penalty}
    config = CatanConfig(num_players=4, map_type="BASE", vps_to_win=8, trading=args.trading)
    envs = [BotCurriculumEnv(config, seed=args.seed * 1000 + e, update_spec_mask=False,
                             reward_fn=make_reward_fn(args.reward, **reward_kwargs)) for e in range(args.envs)]
    core = envs[0].core
    n_agents, n_obs, n_actions = core.n_agents, core.obs_dim, core.n_actions
    curriculum = Curriculum(parse_curriculum(args.curriculum, n_agents), args.advance, args.threshold,
                            args.min_stage_iters, args.max_stage_iters, args.window)
    for env in envs:
        env.set_opponents(*curriculum.current)

    shared = args.exchange == "shared"
    actor = make_net(n_obs, n_actions, n_agents, shared, torch.nn.Tanh)
    q1, q2 = (make_net(n_obs, n_actions, n_agents, shared, torch.nn.ReLU) for _ in range(2))
    q1_targ, q2_targ = copy.deepcopy(q1).requires_grad_(False), copy.deepcopy(q2).requires_grad_(False)
    log_alpha = torch.full((n_agents,), float(np.log(args.init_alpha)), requires_grad=True)

    anchor = None
    if args.init:
        sd = torch.load(args.init, map_location="cpu")["policy"]
        if shared:
            sd = {k: v[0] for k, v in sd.items()}
        try:
            actor.load_state_dict(sd)
        except (RuntimeError, ValueError) as e:
            raise SystemExit(f"{args.init} does not fit this actor; was it made with the same --trading?") from e
        if args.bc_anchor > 0:
            anchor = copy.deepcopy(actor).requires_grad_(False)
    trade_actions = torch.tensor([t in TRADE_TYPES for t, _ in core.action_table])

    actor_opt = torch.optim.Adam(actor.parameters(), args.actor_lr)
    critic_opt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), args.critic_lr)
    alpha_opt = torch.optim.Adam([log_alpha], args.alpha_lr)
    buffers = [AgentBuffer(args.buffer, n_obs, n_actions) for _ in range(n_agents)]
    runner = TableRunner(envs, actor, buffers, n_agents, gen)

    def save(i, final=False):
        ckpt = {"iteration": i, "frames": (i + 1) * args.frames, "args": vars(args), "algo": "sac",
                "policy": export_policy(actor, shared, n_agents),
                "q1": q1.state_dict(), "q2": q2.state_dict(), "log_alpha": log_alpha.detach().clone(),
                "curriculum_stage": curriculum.stage}
        if final:
            ckpt["optimizers"] = [o.state_dict() for o in (actor_opt, critic_opt, alpha_opt)]
        torch.save(ckpt, os.path.join(args.out, f"iter_{i:04d}.pt") if i >= 0
                   else os.path.join(args.out, "iter_before_training.pt"))

    def update(anchor_coef, train_actor, phase_weights):
        o, m, a, r, o2, m2, d = sample_all(buffers, args.batch, gen)
        alpha = log_alpha.exp().detach()                                   # [n]
        # ---- critics
        with torch.no_grad():
            p2, logp2 = masked_policy(actor, o2, m2)
            q_next = torch.min(q1_targ(o2), q2_targ(o2)).masked_fill(~m2, 0.0)
            v_next = (p2 * (q_next - alpha.view(1, -1, 1) * logp2)).sum(-1)
            y = r + args.gamma * (1 - d) * v_next
        qa1 = q1(o).gather(-1, a.unsqueeze(-1)).squeeze(-1)
        qa2 = q2(o).gather(-1, a.unsqueeze(-1)).squeeze(-1)
        # mean over the batch, sum over agents: each agent's networks get the usual per-agent loss
        critic_loss = ((qa1 - y) ** 2 + (qa2 - y) ** 2).mean(0).sum()
        before = (snapshot(q1), snapshot(q2)) if phase_weights is not None else None
        critic_opt.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), args.max_grad_norm)
        critic_opt.step()
        if before is not None:
            apply_common_update(q1, before[0], phase_weights)
            apply_common_update(q2, before[1], phase_weights)
        polyak(q1_targ, q1, args.tau)
        polyak(q2_targ, q2, args.tau)
        out = {"loss_q": float(critic_loss), "q_mean": float(qa1.mean()), "target_mean": float(y.mean())}
        if not train_actor:
            return out

        # ---- actor
        p, logp = masked_policy(actor, o, m)
        with torch.no_grad():
            q_now = torch.min(q1(o), q2(o)).masked_fill(~m, 0.0)
        actor_loss = (p * (alpha.view(1, -1, 1) * logp - q_now)).sum(-1).mean(0).sum()
        if anchor_coef > 0:
            keep = m & ~trade_actions
            with torch.no_grad():
                lq = torch.log_softmax(anchor(o).masked_fill(~keep, float("-inf")), -1)
            lp = torch.log_softmax(actor(o).masked_fill(~keep, float("-inf")), -1)
            kl = (lq.exp() * (lq - lp)).masked_fill(~keep, 0.0).sum(-1)
            rows = keep.sum(-1) > 1
            kl = (kl * rows).sum(0) / rows.sum(0).clamp_min(1)
            actor_loss = actor_loss + anchor_coef * kl.sum()
            out["anchor_kl"] = float(kl.mean())
        before = snapshot(actor) if phase_weights is not None else None
        actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
        actor_opt.step()
        if before is not None:
            apply_common_update(actor, before, phase_weights)

        # ---- temperature, one per agent
        entropy = -(p * logp).sum(-1).detach()                                      # [B, n]
        target = args.target_entropy * torch.log(m.sum(-1).float())                 # [B, n]
        alpha_loss = (log_alpha.view(1, -1) * (entropy - target)).mean(0).sum()
        alpha_opt.zero_grad()
        alpha_loss.backward()
        alpha_opt.step()
        with torch.no_grad():
            log_alpha.clamp_(np.log(1e-4), np.log(10.0))
        out.update(loss_pi=float(actor_loss), entropy=float(entropy.mean()), target_entropy=float(target.mean()))
        return out

    save(-1)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    clog = open(os.path.join(args.out, "curriculum.jsonl"), "a")
    clog.write(json.dumps({"iter": 0, "stage": 0, "to": curriculum.current, "reason": "start"}) + "\n")
    clog.flush()
    window_wins = torch.zeros(n_agents, dtype=torch.long)
    central_weights = None
    pbar = tqdm(total=args.iters)
    for i in range(args.iters):
        stage, (bot, n_bots) = curriculum.stage, curriculum.current
        t0 = time.time()
        d0, f0 = runner.decisions, runner.forced
        runner.collect(args.frames)
        t1 = time.time()
        games = summarise_games([g for env in envs for g in env.finished], n_agents)
        for env in envs:
            env.finished.clear()
        wins, seat_games = games.pop("_wins"), games.pop("_seat_games")

        phase, exchange = None, None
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

        # ---- gradient steps (once every agent has enough data)
        warmup = i < args.critic_warmup
        anchor_coef = 0.0
        if anchor is not None and not warmup:
            decay = 1.0 if args.bc_anchor_iters <= 0 else max(0.0, 1.0 - (i - args.critic_warmup) / args.bc_anchor_iters)
            anchor_coef = args.bc_anchor * decay
        stats = []
        ready = min(b.size for b in buffers) >= max(args.batch, args.learning_starts)
        if ready:
            for _ in range(args.updates):
                stats.append(update(anchor_coef, not warmup, central_weights if phase == "central" else None))
        t2 = time.time()

        change = curriculum.update(int(wins.sum()), seat_games)
        if change:
            for env in envs:
                env.set_opponents(*curriculum.current)
            clog.write(json.dumps({"iter": i + 1, "stage": curriculum.stage, **change}) + "\n")
            clog.flush()

        mean = lambda key: (float(np.mean([s[key] for s in stats if key in s]))           # noqa: E731
                            if any(key in s for s in stats) else None)
        probe = sample_all(buffers, 512, gen) if min(b.size for b in buffers) > 0 else None
        record = {
            "iter": i, "frames": (i + 1) * args.frames, "stage": stage, "bot": bot, "n_bots": n_bots,
            "wins": wins.tolist(), **games,
            "frames_per_game": args.frames / games["games"] if games["games"] else float("nan"),
            "decisions": runner.decisions - d0, "forced_moves": runner.forced - f0,
            "buffer": [b.size for b in buffers], "updates": len(stats),
            "js_diversity": (js_diversity(actor, probe[0].reshape(-1, n_obs), probe[1].reshape(-1, n_actions))
                             if probe is not None else None),
            "param_dist": param_distance(actor, shared),
            "loss_q": mean("loss_q"), "loss_pi": mean("loss_pi"), "q_mean": mean("q_mean"),
            "target_mean": mean("target_mean"), "entropy": mean("entropy"), "target_entropy": mean("target_entropy"),
            "alpha": log_alpha.exp().tolist(), "anchor_coef": anchor_coef, "anchor_kl": mean("anchor_kl"),
            "critic_warmup": warmup, "phase": phase, "exchange": exchange, "curriculum_change": change,
            "collect_seconds": t1 - t0, "update_seconds": t2 - t1,
        }
        log.write(json.dumps(record) + "\n")
        log.flush()
        wr = record["win_rate_vs_bots"]
        pbar.set_description(f"{bot}:{n_bots} win={wr if wr is None else round(wr, 2)} games={games['games']} "
                             f"alpha={float(log_alpha.exp().mean()):.3f}" + (f" {phase}" if phase else ""))
        pbar.update()
        if i % args.save_every == 0 or i == args.iters - 1 or i in args.save_iters:
            save(i, final=i == args.iters - 1)
    log.close()
    clog.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # curriculum (as train_rq2_curriculum.py)
    p.add_argument("--curriculum", default="random:2,value:1,value:2,value:3")
    p.add_argument("--advance", choices=["winrate", "fixed"], default="winrate")
    p.add_argument("--threshold", type=float, default=0.30)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--min-stage-iters", type=int, default=20)
    p.add_argument("--max-stage-iters", type=int, default=100)
    # reward
    p.add_argument("--reward", choices=["simple", "simple_trade"], default="simple_trade")
    p.add_argument("--trade-weight", type=float, default=0.05)
    p.add_argument("--seven-penalty", type=float, default=0.0)
    # SAC
    p.add_argument("--envs", type=int, default=8, help="games played side by side in this process")
    p.add_argument("--frames", type=int, default=2_000, help="env steps collected per iteration (all games)")
    p.add_argument("--updates", type=int, default=200, help="gradient steps per iteration")
    p.add_argument("--batch", type=int, default=256, help="transitions per agent per gradient step")
    p.add_argument("--buffer", type=int, default=100_000, help="replay capacity per agent (~5 KB per transition)")
    p.add_argument("--learning-starts", type=int, default=2_000, help="transitions per agent before updates start")
    p.add_argument("--gamma", type=float, default=0.995, help="discount per own decision")
    p.add_argument("--tau", type=float, default=0.005, help="target-network Polyak rate")
    p.add_argument("--actor-lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--alpha-lr", type=float, default=1e-3)
    p.add_argument("--init-alpha", type=float, default=0.05)
    p.add_argument("--target-entropy", type=float, default=0.3,
                   help="target entropy as a fraction of log(number of legal moves)")
    p.add_argument("--max-grad-norm", type=float, default=10.0)
    # start from imitation learning
    p.add_argument("--init", default=None, help="imitate.py checkpoint for the actors")
    p.add_argument("--critic-warmup", type=int, default=0, help="iterations that train only the critics")
    p.add_argument("--bc-anchor", type=float, default=0.0, help="weight of KL(imitation || actor), non-trade moves")
    p.add_argument("--bc-anchor-iters", type=int, default=0, help="linear decay to 0 over N iterations; 0 = constant")
    # exchange
    p.add_argument("--exchange", choices=["none", "shared", "interleave"], default="none")
    p.add_argument("--central-iters", type=int, default=5)
    p.add_argument("--decentral-iters", type=int, default=15)
    p.add_argument("--central-weighting", choices=["mean", "wins"], default="mean")
    # common
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--trading", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--save-iters", type=int, nargs="*", default=[], help="extra iterations to save, e.g. 199")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    parse_curriculum(args.curriculum)
    return args


if __name__ == "__main__":
    train(parse_args())
