"""Play-time search for trained Catan agents: open-loop MCTS guided by the agent's own networks.

A SearchPlayer plays one seat of a Catanatron game. At each real decision (more than one
legal move) it runs --sims simulations from the current position and plays the most visited
move. Nothing is trained: the search only uses a checkpoint's networks.

  prior      the agent's policy network, p(a | o_k), at the searching agent's decisions (PUCT).
  leaf value the agent's own critic at the leaf: PPO checkpoints (train_rq2*.py) V(o_k);
             SAC checkpoints (train_rq2_sac.py) sum_a pi(a|o_k) min(Q1, Q2)(o_k, a).
             Each simulation's return is the rewards collected along the way (the simple
             reward: 0.1 per VP gained, +1 / -1 at the end) plus that leaf value.
  tree       open loop over the searching agent's own decisions only: a node is a sequence
             of our moves; everything in between (dice, other players, bots) is sampled
             anew in every simulation, which handles the chance and other players' moves
             without chance nodes. --depth bounds our decisions per simulation (a whole turn
             of building and trading is usually 2-5 decisions).
  others     moves of every other seat inside the search are sampled from the same policy
             network applied to that seat's observation (a self-model; the real bots differ).
  hidden     opponents' resource cards are hidden from the agent. Every simulation re-deals
             them at random: the pool of cards held by opponents (19 per resource minus the
             bank minus our hand, all public) is shuffled and dealt back with each opponent's
             public card count, so the search never sees the real hands.
  dice       every simulation rolls with its own RNG, and Python's global RNG (used for robber
             steals) is saved and restored around each search, so searching never draws from the
             real game's randomness. Real dice still diverge between a game with and without
             search once play differs, because Catanatron's value bot evaluates moves on game
             copies that share the real game's dice RNG.

    from mcts import load_agent, SearchPlayer
    agent = load_agent("results/rq2_sac_pilot/simple/runs/none_s0/iter_0199.pt", core)
    player = SearchPlayer(color, core, agent, seat=k, sims=64, depth=4)
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from catanatron.models.enums import RESOURCES
from catanatron.models.player import Player
from torchrl.modules import MultiAgentMLP

from catan_env import CatanCore
from rewardfn import SimpleCatanReward


# ------------------------------------------------------------------ networks
@dataclass
class AgentNets:
    """Policy + critic of one checkpoint (all 4 agents' networks; seat k uses slot k)."""
    policy: MultiAgentMLP
    critic: MultiAgentMLP | None = None          # PPO: V(o)
    q: tuple | None = None                        # SAC: (Q1, Q2)
    kind: str = "ppo"

    def _slot(self, obs: np.ndarray, slot: int) -> torch.Tensor:
        x = torch.zeros(self.policy.n_agents, obs.shape[-1])
        x[slot] = torch.as_tensor(obs)
        return x

    @torch.no_grad()
    def probs(self, obs, mask, slot) -> np.ndarray:
        logits = self.policy(self._slot(obs, slot))[slot]
        logits = logits.masked_fill(~torch.as_tensor(mask), float("-inf"))
        return torch.softmax(logits, -1).numpy()

    @torch.no_grad()
    def value(self, obs, mask, slot) -> float:
        if self.kind == "policy":
            raise SystemExit("this checkpoint has no critic or Q-networks; search needs a leaf value")
        x = self._slot(obs, slot)
        if self.kind == "ppo":
            return float(self.critic(x)[slot, 0])
        m = torch.as_tensor(mask)
        p = torch.softmax(self.policy(x)[slot].masked_fill(~m, float("-inf")), -1)
        q = torch.min(self.q[0](x)[slot], self.q[1](x)[slot]).masked_fill(~m, 0.0)
        return float((p * q).sum())


def _mlp(n_in, n_out, shared, act):
    return MultiAgentMLP(n_agent_inputs=n_in, n_agent_outputs=n_out, n_agents=4, centralised=False,
                         share_params=shared, depth=2, num_cells=256, activation_class=act)


def load_agent(path: str, core: CatanCore) -> AgentNets:
    ckpt = torch.load(path, map_location="cpu")
    policy = _mlp(core.obs_dim, core.n_actions, False, torch.nn.Tanh)
    policy.load_state_dict(ckpt["policy"])
    if "q1" in ckpt:                                      # SAC
        shared = ckpt.get("args", {}).get("exchange") == "shared"
        qs = []
        for key in ("q1", "q2"):
            q = _mlp(core.obs_dim, core.n_actions, shared, torch.nn.ReLU)
            q.load_state_dict(ckpt[key])
            qs.append(q.eval())
        return AgentNets(policy.eval(), q=tuple(qs), kind="sac")
    if "critic" in ckpt:                                  # PPO: shared critic, or one per agent (v1)
        per_agent = next(iter(ckpt["critic"].values())).dim() == 3
        critic = _mlp(core.obs_dim, 1, not per_agent, torch.nn.Tanh)
        critic.load_state_dict(ckpt["critic"])
        return AgentNets(policy.eval(), critic=critic.eval(), kind="ppo")
    return AgentNets(policy.eval(), kind="policy")        # no critic: fine for sims=0, not for search


# ------------------------------------------------------------------ hidden information
def redeal_hidden_hands(game, me_color, rng: np.random.Generator):
    """Shuffle the opponents' resource cards among them, keeping each one's card count.

    Cards that are public during an open player trade stay with their owner: the offerer
    keeps the cards it offered, and every player who accepted keeps the asked cards."""
    state = game.state
    others = [c for c in state.colors if c != me_color]
    keys = {c: [f"P{state.color_to_index[c]}_{r}_IN_HAND" for r in RESOURCES] for c in others}
    held = {c: np.array([state.player_state[k] for k in keys[c]]) for c in others}
    fixed = {c: np.zeros(len(RESOURCES), dtype=int) for c in others}
    if state.is_resolving_trade:
        trade = np.array(state.current_trade[:10])
        offerer = state.colors[state.current_turn_index]
        if offerer in fixed:
            fixed[offerer] += trade[:5]
        for c, accepted in zip(state.colors, state.acceptees):
            if accepted and c in fixed:
                fixed[c] = np.maximum(fixed[c], trade[5:10])
    pool = []
    for c in others:
        fixed[c] = np.minimum(fixed[c], held[c])
        for r, n in enumerate(held[c] - fixed[c]):
            pool += [r] * int(n)
    if not pool:
        return
    rng.shuffle(pool)
    pos = 0
    for c in others:
        n = int((held[c] - fixed[c]).sum())
        counts = np.bincount(np.asarray(pool[pos:pos + n], dtype=int), minlength=len(RESOURCES)) + fixed[c]
        pos += n
        for r, key in enumerate(keys[c]):
            state.player_state[key] = int(counts[r])


# ------------------------------------------------------------------ search
@dataclass
class Node:
    priors: dict | None = None                   # action -> prior (from the first visit)
    n: dict = field(default_factory=dict)
    w: dict = field(default_factory=dict)
    children: dict = field(default_factory=dict)
    visits: int = 0
    value_sum: float = 0.0

    def select(self, legal: np.ndarray, c_puct: float) -> int:
        fpu = self.value_sum / self.visits if self.visits else 0.0      # unvisited moves: node's mean
        sqrt_n = math.sqrt(self.visits + 1)
        uniform = 1.0 / len(legal)
        best, best_score = None, -float("inf")
        for a in legal:
            a = int(a)
            n = self.n.get(a, 0)
            q = self.w[a] / n if n else fpu
            score = q + c_puct * self.priors.get(a, uniform) * sqrt_n / (1 + n)
            if score > best_score:
                best, best_score = a, score
        return best


class SearchPlayer(Player):
    """A Catanatron player that searches with a checkpoint's networks (see module docstring).
    sims=0 plays the raw policy (sampled), which is the paired no-search baseline."""

    def __init__(self, color, core: CatanCore, nets: AgentNets, seat: int, sims=64, depth=4, c_puct=1.0,
                 seed=0):
        super().__init__(color)
        self.core, self.nets, self.seat = core, nets, seat
        self.agent = core.colors.index(color)
        self.sims, self.depth, self.c_puct = sims, depth, c_puct
        self.rng = np.random.default_rng(seed)
        self.search_seconds, self.searches = 0.0, 0

    # -- the real move
    def decide(self, game, playable_actions):
        core, k = self.core, self.agent
        obs, mask = core.observation(game, k), core.legal_action_mask(game, k)
        legal = np.flatnonzero(mask)
        if len(legal) == 1:
            index = int(legal[0])
        elif self.sims <= 0:
            p = self.nets.probs(obs, mask, self.seat)
            index = int(self.rng.choice(len(p), p=p / p.sum()))
        else:
            t0 = time.perf_counter()
            saved = random.getstate()
            index = self.search(game, obs, mask)
            random.setstate(saved)
            self.search_seconds += time.perf_counter() - t0
            self.searches += 1
        return core.index_to_action(game, index, k)

    def search(self, game, obs, mask) -> int:
        root = Node()
        p = self.nets.probs(obs, mask, self.seat)
        root.priors = {int(a): float(p[a]) for a in np.flatnonzero(mask)}
        for _ in range(self.sims):
            self._simulate(game, root)
        # most visited; ties broken by prior
        return max(root.priors, key=lambda a: (root.n.get(a, 0), root.priors[a]))

    # -- one simulation
    def _simulate(self, real_game, root: Node):
        core, k = self.core, self.agent
        g = real_game.copy()
        # own dice: Game.copy() shares the real game's RNG, which would change the real dice
        g.state.random = g.random = random.Random(int(self.rng.integers(2**63)))
        redeal_hidden_hands(g, core.colors[k], self.rng)
        reward = SimpleCatanReward()
        reward.reset(core, g)
        ret, value = 0.0, 0.0
        node, path, depth = root, [], 0
        while True:
            obs, mask = core.observation(g, k), core.legal_action_mask(g, k)
            if node.priors is None:                         # new node: expand and evaluate
                p = self.nets.probs(obs, mask, self.seat)
                node.priors = {int(a): float(p[a]) for a in np.flatnonzero(mask)}
                value = self.nets.value(obs, mask, self.seat)
                break
            if depth == self.depth:
                value = self.nets.value(obs, mask, self.seat)
                break
            a = node.select(np.flatnonzero(mask), self.c_puct)
            path.append((node, a))
            node = node.children.setdefault(a, Node())
            depth += 1
            ret += self._play(g, k, a, reward)
            ret += self._advance(g, reward)
            if core.is_over(g):
                value = 0.0                                 # end-of-game reward is already in ret
                break
        total = ret + value
        for nd, a in path:
            nd.n[a] = nd.n.get(a, 0) + 1
            nd.w[a] = nd.w.get(a, 0.0) + total
        for nd in [root] + [nd.children[a] for nd, a in path]:
            nd.visits += 1
            nd.value_sum += total

    def _play(self, g, agent, index, reward) -> float:
        core = self.core
        g.execute(core.index_to_action(g, index, agent))
        core.skip_forced_rejects(g)
        return float(reward(core, g)[self.agent])

    def _advance(self, g, reward) -> float:
        """Play until the searching agent has a real decision or the game ends."""
        core, k, ret = self.core, self.agent, 0.0
        while not core.is_over(g):
            j = core.current_agent(g)
            mask = core.legal_action_mask(g, j)
            legal = np.flatnonzero(mask)
            if j == k and len(legal) > 1:
                break
            if len(legal) == 1:
                index = int(legal[0])
            else:   # another seat: sample from our policy network on that seat's observation
                p = self.nets.probs(core.observation(g, j), mask, self.seat)
                index = int(self.rng.choice(len(p), p=p / p.sum()))
            ret += self._play(g, j, index, reward)
        return ret
