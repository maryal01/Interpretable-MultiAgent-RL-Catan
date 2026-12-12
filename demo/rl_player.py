"""Our trained agent as a Catanatron player, so Catanatron's web UI (or any Catanatron game) can seat it.

The checkpoint is demo/agent.pt unless DEMO_AGENT points elsewhere. It sees the game exactly as in training and
evaluation (CatanCore.observation / legal_action_mask), picks the highest-scoring legal move (as evaluate.py does),
and plays the network of its seat colour. Training rules, which the demo server enforces: 4 players, no development
cards, no player-to-player trades (bank and port trades are fine).
"""
import os
from pathlib import Path

import torch
from catanatron.models.enums import ActionType
from catanatron.models.player import Player

from catan_env import CatanConfig, CatanCore
from runeval import load_policy_net

CHECKPOINT = os.environ.get("DEMO_AGENT", str(Path(__file__).with_name("agent.pt")))
_loaded = {}


def model():
    """(core, network, checkpoint metadata), loaded once per process: the web server rebuilds players every request."""
    if not _loaded:
        meta = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        core = CatanCore(CatanConfig(num_players=4, map_type="BASE", vps_to_win=8,
                                     spot_features=bool(meta.get("spot_features")),
                                     need_features=bool(meta.get("need_features"))))
        net, _ = load_policy_net(CHECKPOINT, core)
        _loaded.update(core=core, net=net, meta=meta)
    return _loaded["core"], _loaded["net"], _loaded["meta"]


class RLAgent(Player):
    """Our multi-agent PPO agent: imitation of the value bot, then PPO against value bots (a 4-player opponent
    curriculum). Needs 4-player games."""

    LABEL = "RL agent (ours)"

    def decide(self, game, playable_actions):
        core, net, _ = model()
        agent = core.colors.index(self.color)
        mask = core.legal_action_mask(game, agent)
        if not mask.any():  # a decision it never trained on (answering a player trade offer)
            reject = [a for a in playable_actions if a.action_type == ActionType.REJECT_TRADE]
            return (reject or playable_actions)[0]
        obs = core.observation(game, agent)
        x = torch.zeros(core.n_agents, obs.shape[0])
        x[agent] = torch.as_tensor(obs)
        with torch.no_grad():
            logits = net(x)[agent].masked_fill(~torch.as_tensor(mask), float("-inf"))
        return core.index_to_action(game, int(logits.argmax()), agent)
