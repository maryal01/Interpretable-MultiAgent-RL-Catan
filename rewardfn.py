import numpy as np
from collections import defaultdict
from catanatron.models.decks import CITY_COST_FREQDECK, ROAD_COST_FREQDECK, SETTLEMENT_COST_FREQDECK
from catanatron.models.enums import CITY, RESOURCES, SETTLEMENT, ActionType
from catanatron.players.value import base_fn
from catanatron.state_functions import (get_actual_victory_points, get_largest_army,
                                        get_longest_road_color, get_player_buildings,
                                        get_player_freqdeck, player_key)

BUILDS = {
    "settlement": (np.array(SETTLEMENT_COST_FREQDECK), 1.0),
    "city": (np.array(CITY_COST_FREQDECK), 1.0),
    "road": (np.array(ROAD_COST_FREQDECK), 0.25)
}

def build_limits(game, color):
    key = player_key(game.state, color)
    pieces = lambda piece: game.state.player_state[f"{key}_{piece}_AVAILABLE"]
    return {
        "settlement": min(pieces("SETTLEMENTS"), len(game.state.board.buildable_node_ids(color))),
        "city": min(pieces("CITIES"), len(get_player_buildings(game.state, color, SETTLEMENT))),
        "road": min(pieces("ROADS"), len(game.state.board.buildable_edges(color))),
    }

def hand_utility(hand, limits, seven_penalty=0.0):
    left, utility = np.array(hand), 0.0
    for build, (cost, value) in BUILDS.items():
        count = min(limits[build], min(left[cost > 0] // cost[cost > 0]))
        left = left - count * cost
        utility += count * value

    partial = 0.0
    for build, (cost, value) in BUILDS.items():
        if limits[build]:
            covered = np.minimum(left, cost).sum() / cost.sum()
            partial = max(partial, value * covered)
    utility += partial

    if sum(hand) > 7:
        utility -= seven_penalty * (sum(hand) // 2) / 6
    return float(utility)

def trade_gains(game, action, seven_penalty=0.0):
    gives, asks, partner = np.array(action.value[:5]), np.array(action.value[5:10]), action.value[10]
    gains = {}
    for color, received in ((action.color, asks - gives), (partner, gives - asks)):
        after = np.array(get_player_freqdeck(game.state, color))
        limits = build_limits(game, color)
        after_trade = hand_utility(after, limits, seven_penalty)
        before_trade = hand_utility(after - received, limits, seven_penalty)

        gains[color] = after_trade - before_trade
    return gains


def produced(game, color):                      # the resources the player's buildings produce
    per_node = game.state.board.map.node_production
    nodes = get_player_buildings(game.state, color, SETTLEMENT) + get_player_buildings(game.state, color, CITY)
    return {resource for n in nodes for resource in per_node[n]}

def needed_cards(game, action):
    """Player and bank trades: for each trader, cards received minus cards given of resources it doesn't produce."""
    if action.action_type == ActionType.CONFIRM_TRADE:
        gives, asks = np.array(action.value[:5]), np.array(action.value[5:10])
        sides = ((action.color, asks - gives), (action.value[10], gives - asks))
    elif action.action_type == ActionType.MARITIME_TRADE:
        received = np.zeros(5)
        received[RESOURCES.index(action.value[-1])] += 1
        for resource in action.value[:-1]:
            if resource is not None:
                received[RESOURCES.index(resource)] -= 1
        sides = ((action.color, received),)
    else:
        return {}
    out = {}
    for color, received in sides:
        have = produced(game, color)
        out[color] = float(sum(n for r, n in zip(RESOURCES, received) if r not in have))
    return out


class InitialRewardFunction:
    def __init__(self, vp_weight = 0.1, win = 1, loss = -1, trade_weight = 0.0, seven_penalty = 0.0):
        self.vp_weight = vp_weight
        self.loss_reward = loss
        self.win_reward = win
        self.trade_weight = trade_weight
        self.seven_penalty = seven_penalty

    def reset(self, core, game):
        self.prev_vp = defaultdict(float)

    def __call__(self, core, game):
        rewards = np.zeros(core.n_agents, dtype=np.float32)

        for i, color in enumerate(core.colors):
            current = get_actual_victory_points(game.state, color)
            rewards[i] = self.vp_weight * (current - self.prev_vp[color])
            self.prev_vp[color] = current

        if self.trade_weight and game.state.action_records:
            action = game.state.action_records[-1].action
            if action.action_type == ActionType.CONFIRM_TRADE:
                for color, gain in trade_gains(game, action, self.seven_penalty).items():
                    rewards[core.colors.index(color)] += self.trade_weight * gain

        winner = game.winning_color()
        if winner is not None:
            rewards[:] += self.loss_reward
            winning_index = core.colors.index(winner)
            rewards[winning_index] += self.win_reward - self.loss_reward

        return rewards


class SimpleCatanReward:
    def __init__(self, vp_weight=0.1, win=1.0, loss=-1.0, truncation=-1.2, trade_weight=0.0, production_weight=0.0,
                 diversity_weight=0.0, trade_need_weight=0.0):
        self.vp_weight = vp_weight
        self.loss_reward = loss
        self.win_reward = win
        self.truncation_reward = truncation     # paid when the turn limit is hit
        self.trade_weight = trade_weight        # times each trader's utility gain; 0 = no trade reward
        self.production_weight = production_weight  # times the gain in production; 0 = no production reward
        self.diversity_weight = diversity_weight    # per new resource type produced; 0 = no diversity reward
        self.trade_need_weight = trade_need_weight  # per card traded for, of a resource the trader doesn't produce

    def points(self, game, color):              # VP counted rule by rule, no VP cards
        state = game.state
        pts = len(get_player_buildings(state, color, SETTLEMENT))   # 1 VP each
        pts += 2 * len(get_player_buildings(state, color, CITY))    # 2 VP each
        if get_longest_road_color(state) == color:                  # 2 VP
            pts += 2
        if get_largest_army(state)[0] == color:                     # 2 VP
            pts += 2
        return pts

    def production(self, game, color):          # expected cards per dice roll, ignoring the robber
        per_node = game.state.board.map.node_production
        settlements = sum(sum(per_node[n].values()) for n in get_player_buildings(game.state, color, SETTLEMENT))
        cities = sum(sum(per_node[n].values()) for n in get_player_buildings(game.state, color, CITY))
        return settlements + 2 * cities

    def diversity(self, game, color):           # how many of the 5 resources the player's buildings produce
        per_node = game.state.board.map.node_production
        nodes = get_player_buildings(game.state, color, SETTLEMENT) + get_player_buildings(game.state, color, CITY)
        return len({resource for n in nodes for resource in per_node[n]})

    def reset(self, core, game):
        self.prev_vp = {c: self.points(game, c) for c in core.colors}
        self.prev_production = {c: 0.0 for c in core.colors}
        self.prev_diversity = {c: 0 for c in core.colors}
        self.finished = False                   # end-of-game reward paid once
        self.records_seen = 0                   # action records already checked for trades

    def __call__(self, core, game):
        rewards = np.zeros(core.n_agents, dtype=np.float32)

        for i, color in enumerate(core.colors):
            current = self.points(game, color)
            rewards[i] = self.vp_weight * (current - self.prev_vp[color])
            self.prev_vp[color] = current
            if self.production_weight:
                production = self.production(game, color)
                rewards[i] += self.production_weight * (production - self.prev_production[color])
                self.prev_production[color] = production
            if self.diversity_weight:
                diversity = self.diversity(game, color)
                rewards[i] += self.diversity_weight * (diversity - self.prev_diversity[color])
                self.prev_diversity[color] = diversity

        if self.trade_weight and game.state.action_records:
            action = game.state.action_records[-1].action
            if action.action_type == ActionType.CONFIRM_TRADE:
                for color, gain in trade_gains(game, action).items():
                    rewards[core.colors.index(color)] += self.trade_weight * gain

        if self.trade_need_weight:
            records = game.state.action_records
            for record in records[self.records_seen:]:  # bots can move several times between two calls
                for color, cards in needed_cards(game, record.action).items():
                    rewards[core.colors.index(color)] += self.trade_need_weight * cards
            self.records_seen = len(records)

        terminated, truncated = core.status(game)
        if (terminated or truncated) and not self.finished:
            self.finished = True
            winner = game.winning_color()
            if winner is None:
                rewards[:] += self.truncation_reward
            else:
                rewards[:] += self.loss_reward
                winning_index = core.colors.index(winner)
                rewards[winning_index] += self.win_reward - self.loss_reward

        return rewards


# Catanatron's value bot formula with our weights, in thousandths of a reward (100 = 0.1).
VALUE_WEIGHTS = {
    "public_vps": 100,
    "production": 300,              # includes resource variety; tiles under the robber don't count
    "enemy_production": 0,          # off, so agents aren't paid to target opponents (RQ1)
    "num_tiles": 1,
    "reachable_production_0": 0,
    "reachable_production_1": 30,   # spots one road away
    "buildable_nodes": 20,
    "longest_road": 1,              # per road, while there is nowhere to build
    "hand_synergy": 50,             # how close the hand is to a city and a settlement
    "hand_resources": 1,
    "discard_penalty": -20,         # over 7 cards
    "hand_devs": 10,
    "army_size": 10,
}

class ValueReward(SimpleCatanReward):
    """Pays the change in the value bot's score instead of the change in VP; same win/loss rewards."""
    def __init__(self, win=1.0, loss=-1.0, truncation=-1.2, trade_weight=0.0, weights=VALUE_WEIGHTS):
        super().__init__(vp_weight=0.001, win=win, loss=loss, truncation=truncation, trade_weight=trade_weight)
        self.score = base_fn(weights)

    def points(self, game, color):
        return self.score(game, color)


class TradeUtilityReward(SimpleCatanReward):
    """SimpleCatanReward plus a shaping bonus for useful trades.

    When a trade completes (CONFIRM_TRADE), each side gets
        trade_weight * (hand_utility(hand after) - hand_utility(hand before))
    where hand_utility counts the builds the hand pays for (settlement / city 1.0,
    road 0.25) plus partial credit toward the next one. A trade that turns
    useless cards into a city is rewarded; giving away what you needed is
    penalised. Everything else (VP deltas, win / loss / truncation) is exactly
    SimpleCatanReward, so comparing "simple" vs "simple_trade" isolates the bonus.

    Unlike SimpleCatanReward's own trade_weight (which looks only at the last action),
    every completed trade since the previous call is paid, exactly once (forced rejects
    or bot moves can follow a confirm). The parent's trade bonus is switched off so
    trades are not paid twice. Only matters with trading on."""

    def __init__(self, trade_weight=0.05, seven_penalty=0.0, **kwargs):
        super().__init__(trade_weight=0.0, **kwargs)    # parent's trade bonus off: paid here instead
        self.utility_weight = trade_weight
        self.seven_penalty = seven_penalty

    def reset(self, core, game):
        super().reset(core, game)
        self._paid_upto = len(game.state.action_records)

    def __call__(self, core, game):
        rewards = super().__call__(core, game)
        records = game.state.action_records
        if self.utility_weight and len(records) > self._paid_upto:
            for record in records[self._paid_upto:]:
                if record.action.action_type == ActionType.CONFIRM_TRADE:
                    for color, gain in trade_gains(game, record.action, self.seven_penalty).items():
                        rewards[core.colors.index(color)] += self.utility_weight * gain
            self._paid_upto = len(records)
        return rewards


REWARD_FUNCTIONS = {
    "value": ValueReward,
    "initial": InitialRewardFunction,
    "simple": SimpleCatanReward,
    "simple_trade": TradeUtilityReward,
}

def make_reward_fn(name="simple", **kwargs):
    """Build a reward function by name. kwargs go to that class's __init__."""
    if name not in REWARD_FUNCTIONS:
        raise ValueError(f"unknown reward function {name!r}; choose from {sorted(REWARD_FUNCTIONS)}")
    return REWARD_FUNCTIONS[name](**kwargs)