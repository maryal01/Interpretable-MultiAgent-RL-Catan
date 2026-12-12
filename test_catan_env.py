import functools

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from torchrl.collectors import Collector
from torchrl.envs import check_env_specs
from torchrl.modules import MultiAgentMLP
from torchrl.envs.utils import step_mdp

from catanatron.models.enums import RESOURCES, ActionType
from catanatron.state_functions import get_player_freqdeck
from catan_env import (ACTION, ACTION_MASK, ACTIVE, OBS, REWARD, CatanConfig, CatanCore, IllegalActionError,
                       _masked_random_policy, make_env)
from evaluate import play_match, random_policy
from rewardfn import make_reward_fn
from train import own_move_advantage

CONFIGS = [CatanConfig(num_players=3), CatanConfig(num_players=4), CatanConfig(num_players=4, map_type="BASE",
                                                                                vps_to_win=10, turn_limit=1000)]
IDS = ["3p-mini", "4p-mini", "4p-base"]


def play_random_game(core, seed, check=lambda game: None):
    rng = np.random.default_rng(seed)
    game = core.new_game(seed)
    while not core.is_over(game):
        check(game)
        core.apply(game, core.current_agent(game), int(rng.choice(core.legal_indices(game))))
    return game

# -------------------------------------------------------------------- core
@pytest.mark.parametrize("dev_cards", [True, False])
def test_dev_cards_flag(dev_cards):
    core = CatanCore(CatanConfig(dev_cards=dev_cards))
    buy = core.action_table.index((ActionType.BUY_DEVELOPMENT_CARD, None))
    offered = []  # was "buy a dev card" a legal move at each step?

    def check(game):
        offered.append(core.legal_action_mask(game, core.current_agent(game))[buy])

    bought = 0
    for seed in range(3):
        game = play_random_game(core, seed, check)
        bought += sum(r.action.action_type == ActionType.BUY_DEVELOPMENT_CARD for r in game.state.action_records)

    if dev_cards:
        assert bought > 0, "control: random play does buy cards when they're on"
    else:
        assert bought == 0 and not any(offered)
        
@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_masks_and_action_indices(config):
    core = CatanCore(config)
    robber_steals = 0

    def check(game):
        nonlocal robber_steals
        agent, order = core.current_agent(game), game.state.colors
        mask = core.legal_action_mask(game, agent)
        assert set(np.flatnonzero(mask)) == {core.action_to_index(game, a) for a in game.playable_actions}
        for a in game.playable_actions:
            assert core.index_to_action(game, core.action_to_index(game, a), agent) == a  # round trip
            if a.action_type == ActionType.MOVE_ROBBER and a.value[1] is not None:  # relative victims
                offset = (order.index(a.value[1]) - order.index(a.color)) % core.n_agents
                assert core.action_table[core.action_to_index(game, a)][1][1] == core.colors[offset]
                robber_steals += 1
        assert not any(core.legal_action_mask(game, o).any() for o in range(core.n_agents) if o != agent)

    for seed in range(2):
        play_random_game(core, seed, check)
    assert robber_steals > 0


def test_same_seed_same_game():
    core = CatanCore()

    def trace(seed):
        obs = []
        play_random_game(core, seed, lambda g: obs.append(core.observation(g, core.current_agent(g))))
        return np.stack(obs)

    assert np.array_equal(trace(7), trace(7))


def test_illegal_actions_raise():
    core = CatanCore()
    game = core.new_game(0)
    agent = core.current_agent(game)
    legal = set(core.legal_indices(game))
    with pytest.raises(IllegalActionError):
        core.apply(game, (agent + 1) % core.n_agents, next(iter(legal)))  # not your turn
    with pytest.raises(IllegalActionError):
        core.apply(game, agent, next(i for i in range(core.n_actions) if i not in legal))


@pytest.mark.parametrize("trading", [False, True])
def test_spot_features(trading):
    plain, core = CatanCore(CatanConfig(trading=trading)), CatanCore(CatanConfig(trading=trading, spot_features=True))
    assert core.n_actions == plain.n_actions and core.obs_dim == plain.obs_dim + 54 * 5
    for seed in (0, 1, 0):  # a new map replaces the cached one
        game = core.new_game(seed)
        obs = core.observation(game, 0)
        assert obs.shape == (core.obs_dim,) and np.array_equal(obs[:plain.obs_dim], plain.observation(game, 0))
        for name, value in zip(core.feature_names[plain.obs_dim:], obs[plain.obs_dim:]):
            node, resource = name.removeprefix("SPOT").split("_")
            tiles = [t for t in game.state.board.map.adjacent_tiles[int(node)] if t.resource == resource]
            cards = sum((6 - abs(7 - t.number)) / 36 for t in tiles)  # worked out from the tiles
            assert value == pytest.approx(10 * cards, abs=1e-5)


# --------------------------------------------------------------------- env
@pytest.mark.parametrize("config", CONFIGS, ids=IDS)
def test_specs_and_full_game(config):
    env = make_env(seed=1, **vars(config))
    check_env_specs(env)
    td = env.rollout(5000, policy=_masked_random_policy(), break_when_any_done=True)
    n = config.num_players
    assert td[OBS].shape[-2] == n and (td[ACTIVE].sum(-1) == 1).all()
    chosen = td[ACTION_MASK].gather(-1, td[ACTION].unsqueeze(-1)).squeeze(-1)
    assert chosen[td[ACTIVE]].all(), "the acting player's action is always legal"
    assert td["next", "done"][-1].all() and not td["next", "done"][:-1].any()
    assert not td["next", *REWARD][:-1].any()
    if td["next", "terminated"][-1].all():
        assert sorted(td["next", *REWARD][-1].squeeze(-1).tolist()) == [-1.0] * (n - 1) + [1.0]


def test_env_matches_core_step_by_step():
    """The env reports exactly what the core says for a game with the same seed and moves."""
    env = make_env(seed=123)
    td = env.reset()
    core = CatanCore()
    game = core.new_game(env.last_game_seed)
    rng = np.random.default_rng(0)
    while True:
        agent = core.current_agent(game)
        assert bool(td[ACTIVE][agent]) and int(td[ACTIVE].sum()) == 1
        for i in range(core.n_agents):
            assert np.array_equal(td[OBS][i].numpy(), core.observation(game, i))
        assert np.array_equal(td[ACTION_MASK][agent].numpy(), core.legal_action_mask(game, agent))
        action = int(rng.choice(core.legal_indices(game)))
        core.apply(game, agent, action)
        td = env.step(td.set(ACTION, torch.full((core.n_agents,), action)))
        assert np.array_equal(td["next", *REWARD].squeeze(-1).numpy(), core.rewards(game))
        assert bool(td["next", "done"]) == core.is_over(game)
        if core.is_over(game):
            break
        td = step_mdp(td)


def test_illegal_action_in_env_raises():
    env = make_env(seed=0)
    td = env.reset()
    agent = int(td[ACTIVE].nonzero())
    illegal = int((~td[ACTION_MASK][agent]).nonzero()[0])
    with pytest.raises(IllegalActionError):
        env.step(td.set(ACTION, torch.full((4,), illegal)))


def test_bots_play_inside_step():
    env = make_env(seed=3, bots=("weighted",), trading=True)
    check_env_specs(env)
    td = env.rollout(3000, policy=_masked_random_policy(), break_when_any_done=True)
    bot = next(iter(env.bot_players))
    assert not td[ACTIVE][:, bot].any() and (td[ACTIVE].sum(-1) == 1).all()
    colors = {r.action.color for r in env.game.state.action_records}
    assert env.core.colors[bot] in colors and td["next", "done"][-1].all()


def test_auto_reset_and_multiprocess_collector():
    env = make_env(seed=2)
    td = env.rollout(2500, policy=_masked_random_policy(), break_when_any_done=False)
    assert td["next", "done"].sum() >= 2 and (td[ACTIVE].sum(-1) == 1).all()

    envs = [functools.partial(make_env, seed=s) for s in range(2)]
    collector = Collector(envs, _masked_random_policy(), num_collectors=2, sync=True,
                          frames_per_batch=400, total_frames=800)
    frames = sum(batch.numel() for batch in collector)
    collector.shutdown()
    assert frames >= 800


# -------------------------------------------------------------------- eval
@pytest.mark.parametrize("n", [3, 4])
def test_play_match(n):
    result = play_match([random_policy(0)] + ["random"] * (n - 1), n_games=4, config=CatanConfig(num_players=n))
    assert result.wins.sum() + result.truncated == 4 and len(result.robber) == n
    for r in result.robber:
        assert r["steals_from_leader"] <= r["clear_leader_steals"] <= r["steals"]


def test_play_match_with_trading():
    seats = [random_policy(0), random_policy(1), "random", "random"]  # policies offer, policies and bots answer
    result = play_match(seats, n_games=2, config=CatanConfig(trading=True))
    assert result.wins.sum() + result.truncated == 2
    assert sum(t["offers"] for t in result.trade) > 0 and "yes if good" in result.table()
    for t in result.trade:
        assert t["helped"] + t["hurt"] <= t["trades"] and t["built_after"] <= t["trades"]
        assert t["yes_good"] <= t["asked_good"] and t["asked_good"] + t["asked_bad"] <= t["accepts"] + t["rejects"]


def test_illegal_policy_is_caught():
    with pytest.raises(IllegalActionError):
        play_match([lambda obs, mask: int((~mask).nonzero()[0][0])] + ["random"] * 3, n_games=1)


# ------------------------------------------------------------------ reward
@pytest.mark.parametrize("name, kwargs", [("initial", {}), ("simple", {"truncation": 0}),
                                          ("simple_trade", {"truncation": 0})])
def test_trade_reward_only_pays_the_two_traders(name, kwargs):
    reward_fn = make_reward_fn(name, vp_weight=0, win=0, loss=0, trade_weight=1.0, **kwargs)  # trade part only
    core = CatanCore(CatanConfig(trading=True), reward_fn=reward_fn)
    rng, game, trades, paid = np.random.default_rng(0), core.new_game(0), 0, False
    while not core.is_over(game):
        action = core.apply(game, core.current_agent(game), int(rng.choice(core.legal_indices(game))))
        rewards = core.rewards(game)
        if action.action_type == ActionType.CONFIRM_TRADE:
            traders = [core.colors.index(c) for c in (action.color, action.value[10])]
            others = [i for i in range(core.n_agents) if i not in traders]
            assert not rewards[others].any()
            trades += 1
            paid |= bool(rewards[traders].any())
        else:
            assert not rewards.any()
    assert trades > 0 and paid


def test_production_reward_adds_up_to_final_production():
    reward_fn = make_reward_fn("simple", vp_weight=0, win=0, loss=0, truncation=0, production_weight=1.0)
    core = CatanCore(reward_fn=reward_fn)
    rng, game, total = np.random.default_rng(0), core.new_game(0), np.zeros(4)
    while not core.is_over(game):
        core.apply(game, core.current_agent(game), int(rng.choice(core.legal_indices(game))))
        total += core.rewards(game)
    final = [reward_fn.production(game, c) for c in core.colors]
    assert min(final) > 0 and np.allclose(total, final, atol=1e-4)


def test_diversity_reward_pays_once_per_new_resource():
    reward_fn = make_reward_fn("simple", vp_weight=0, win=0, loss=0, truncation=0, diversity_weight=1.0)
    core = CatanCore(reward_fn=reward_fn)
    rng, game, total = np.random.default_rng(0), core.new_game(0), np.zeros(4)
    while not core.is_over(game):
        action = core.apply(game, core.current_agent(game), int(rng.choice(core.legal_indices(game))))
        rewards = core.rewards(game)
        if action.action_type != ActionType.BUILD_SETTLEMENT:  # includes the two initial placements
            assert not rewards.any()
        total += rewards
    final = [reward_fn.diversity(game, c) for c in core.colors]
    assert min(final) > 0 and max(final) <= 5 and np.allclose(total, final)


def test_value_reward_adds_up_to_score():
    reward_fn = make_reward_fn("value", win=0, loss=0, truncation=0)
    core = CatanCore(reward_fn=reward_fn)
    rng, game, total = np.random.default_rng(0), core.new_game(0), np.zeros(4)
    start = np.array([reward_fn.points(game, c) for c in core.colors])
    while not core.is_over(game):
        action = core.apply(game, core.current_agent(game), int(rng.choice(core.legal_indices(game))))
        rewards = core.rewards(game)
        if action.action_type in (ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY):
            assert rewards[core.colors.index(action.color)] > 0  # spending cards never outweighs the build
        total += rewards
    final = np.array([reward_fn.points(game, c) for c in core.colors])
    assert np.allclose(total, (final - start) / 1000, atol=1e-3)


# ---------------------------------------------------------------- advantage
@pytest.mark.parametrize("everyone_acts", [True, False])
def test_own_move_advantage_is_gae_over_own_moves(everyone_acts):
    torch.manual_seed(0)
    T, gamma, lmbda = 23, 0.9, 0.8
    reward, value, next_value = torch.randn(3, T, 4, 1)
    done = torch.zeros(T, 4, 1, dtype=torch.bool)
    done[9] = True  # one finished game, then one cut off by the end of the batch
    mask = torch.ones(T + 1, 4, dtype=torch.bool) if everyone_acts else \
        torch.randint(4, (T + 1, 1)) == torch.arange(4)
    next_value[:-1] = torch.where(done[:-1], next_value[:-1], value[1:])
    td = TensorDict({"agents": {"state_value": value, "mask": mask[:-1]},
                     "next": {"agents": {"reward": reward, "state_value": next_value, "mask": mask[1:],
                                         "done": done, "terminated": done}}}, [T])
    own_move_advantage(td, gamma, lmbda)

    for i in range(4):
        own, after = mask[:-1, i].nonzero().flatten().tolist(), 0.0
        for k in reversed(range(len(own))):
            t = own[k]
            stop = own[k + 1] - 1 if k + 1 < len(own) else T - 1  # last row before its next own move
            ended = done[t:stop + 1, i].any()
            if ended:
                stop = t + int(done[t:stop + 1, i].nonzero()[0, 0])
            last = ended or k + 1 == len(own)
            gain = reward[t, i] + gamma * reward[t + 1:stop + 1, i].sum()
            bootstrap = 0.0 if ended else next_value[stop, i]
            after = gain + gamma * bootstrap - value[t, i] + gamma * lmbda * (0.0 if last else after)
            assert torch.allclose(td["advantage"][t, i], after, atol=1e-5)
            assert torch.allclose(td["value_target"][t, i], after + value[t, i], atol=1e-5)


def test_spot_head_scores_only_settlements_and_starts_as_the_mlp():
    from catan_env import SpotHead
    from runeval import load_policy_net
    core = CatanCore(CatanConfig(trading=False, spot_features=True))
    torch.manual_seed(0)
    mlp = MultiAgentMLP(n_agent_inputs=core.obs_dim, n_agent_outputs=core.n_actions, n_agents=4, centralised=False,
                        share_params=False, depth=2, num_cells=256, activation_class=torch.nn.Tanh)
    head = SpotHead(mlp, core)
    game = core.new_game(3)
    rng = np.random.default_rng(0)
    for _ in range(9):  # into the setup, so players own settlements
        core.apply(game, core.current_agent(game), int(rng.choice(core.legal_indices(game))))
    obs = torch.as_tensor(np.stack([core.observation(game, i) for i in range(4)]))
    assert torch.equal(head(obs), mlp(obs))  # zero output layer
    with torch.no_grad():
        head.w2.normal_()
    diff = (head(obs) - mlp(obs)).abs() > 0
    settle = torch.zeros(core.n_actions, dtype=torch.bool)
    settle[head.action_idx] = True
    assert diff[:, settle].all() and not diff[:, ~settle].any()
    # the score depends on what the player already produces
    owned = obs[..., head.settle_idx].sum(-1) + obs[..., head.city_idx].sum(-1)
    assert owned.max() > 0
    bare = obs.clone(); bare[..., head.settle_idx] = 0; bare[..., head.city_idx] = 0
    i = int(owned.argmax())
    assert not torch.allclose(head(bare)[i, settle], head(obs)[i, settle])
    # a checkpoint marked spot_head loads back into a SpotHead
    import tempfile, os
    path = os.path.join(tempfile.mkdtemp(), "c.pt")
    torch.save({"policy": head.state_dict(), "iteration": 7, "spot_head": True}, path)
    net, it = load_policy_net(path, core)
    assert it == 7 and isinstance(net, SpotHead) and torch.allclose(net(obs), head(obs))


def test_need_features():
    plain, core = CatanCore(CatanConfig(trading=True)), CatanCore(CatanConfig(trading=True, need_features=True))
    assert core.obs_dim == plain.obs_dim + 15
    rng = np.random.default_rng(1)
    game = core.new_game(1)
    for _ in range(200):
        core.apply(game, core.current_agent(game), int(rng.choice(core.legal_indices(game))))
    for agent in range(4):
        obs = core.observation(game, agent)
        assert np.array_equal(obs[:plain.obs_dim], plain.observation(game, agent))
        need = dict(zip(core.feature_names[plain.obs_dim:], obs[plain.obs_dim:]))
        color = core.colors[agent]
        reward = make_reward_fn("simple")
        assert sum(need[f"NEED_PRODUCTION_{r}"] for r in RESOURCES) == pytest.approx(10 * reward.production(game, color))
        hand = dict(zip(RESOURCES, get_player_freqdeck(game.state, color)))
        assert need["NEED_CITY_ORE"] == max(3 - hand["ORE"], 0) and need["NEED_CITY_WOOD"] == 0
        assert need["NEED_SETTLEMENT_WOOD"] == max(1 - hand["WOOD"], 0)


def test_trade_need_reward_pays_cards_of_unproduced_resources():
    from rewardfn import needed_cards, produced
    from catanatron.models.enums import Action
    core = CatanCore(CatanConfig(trading=True), reward_fn=make_reward_fn("simple", trade_need_weight=0.5))
    rng = np.random.default_rng(2)
    game = core.new_game(2)
    while game.state.is_initial_build_phase:
        core.apply(game, core.current_agent(game), int(rng.choice(core.legal_indices(game))))
    a, b = core.colors[0], core.colors[1]
    lack_a = [r for r in RESOURCES if r not in produced(game, a)]
    have_a = [r for r in RESOURCES if r in produced(game, a)]
    assert lack_a and have_a
    value = [0] * 10
    value[RESOURCES.index(have_a[0])] = 2  # a gives 2 of something it produces
    value[5 + RESOURCES.index(lack_a[0])] = 1  # for 1 it doesn't
    gains = needed_cards(game, Action(a, ActionType.CONFIRM_TRADE, (*value, b)))
    assert gains[a] == 1.0
    assert gains[b] == (2.0 if have_a[0] not in produced(game, b) else 0.0) - (lack_a[0] not in produced(game, b))
    bank = needed_cards(game, Action(a, ActionType.MARITIME_TRADE, (have_a[0],) * 4 + (lack_a[0],)))
    assert bank == {a: 1.0}
    assert needed_cards(game, Action(a, ActionType.END_TURN, None)) == {}
    # over a game, the reward (with every other part off) adds up to those trade gains
    reward = make_reward_fn("simple", vp_weight=0, win=0, loss=0, truncation=0, trade_need_weight=0.5)
    reward.reset(core, game)
    reward.records_seen = k = len(game.state.action_records)
    total, expected = np.zeros(4), np.zeros(4)
    for _ in range(2000):
        if core.is_over(game):
            break
        core.apply(game, core.current_agent(game), int(rng.choice(core.legal_indices(game))))
        for record in game.state.action_records[k:]:
            for color, cards in needed_cards(game, record.action).items():
                expected[core.colors.index(color)] += 0.5 * cards
        k = len(game.state.action_records)
        total += reward(core, game)
    assert np.abs(expected).sum() > 0 and np.allclose(total, expected)


def test_kl_to_reference_is_zero_for_the_same_policy_and_positive_after_a_change():
    import copy
    from tensordict import TensorDict
    from train import kl_to_reference
    net = torch.nn.Linear(4, 3)
    ref = copy.deepcopy(net).requires_grad_(False)
    legal = torch.tensor([[[True, True, False], [True, True, True]]])  # 1 step, 2 agents
    data = TensorDict({("agents", "observation"): torch.randn(1, 2, 4), ("agents", "action_mask"): legal,
                       ("agents", "mask"): torch.tensor([[True, False]])}, batch_size=[1])
    assert kl_to_reference(data, net, ref).item() == pytest.approx(0.0, abs=1e-7)
    with torch.no_grad():
        net.bias += torch.tensor([1.0, -1.0, 5.0])  # the illegal move's change must not count
    kl = kl_to_reference(data, net, ref)
    assert kl.item() > 0
    kl.backward()
    assert net.weight.grad is not None


def test_bc_weight_stays_during_warmup_then_decays():
    from train import bc_weight_at
    assert bc_weight_at(0, 0.2, 0.995, 50) == bc_weight_at(50, 0.2, 0.995, 50) == 0.2
    assert bc_weight_at(150, 0.2, 0.995, 50) == pytest.approx(0.2 * 0.995 ** 100)
    assert bc_weight_at(400, 0.2, 1.0, 50) == 0.2  # default: no decay


def test_imitation_resume_loads_the_checkpoint(tmp_path):
    import train_imitation_learning as il
    il.train(rounds=1, games=1, keep=1, epochs=1, trading=False, ckpt_dir=str(tmp_path / "a"))
    first = torch.load(tmp_path / "a" / "iter_0000.pt", weights_only=False)
    il.train(rounds=1, games=1, keep=1, epochs=1, lr=0.0, trading=False, ckpt_dir=str(tmp_path / "b"),
             resume=str(tmp_path / "a" / "iter_0000.pt"))  # lr 0: weights stay as loaded
    second = torch.load(tmp_path / "b" / "iter_0000.pt", weights_only=False)
    for part in ("policy", "critic"):
        for k, v in first[part].items():
            assert torch.equal(v, second[part][k])
    assert second["resume"].endswith("iter_0000.pt")



def test_imitation_setup_weight_marks_only_starting_placements(tmp_path):
    import train_imitation_learning as il
    core = CatanCore(CatanConfig(num_players=4, map_type="BASE", vps_to_win=8, trading=False, max_offers_per_turn=0))
    policy_net = il.make_net(core, core.n_actions, share_params=False)
    for obs, mask, label, ret, weight in il.play_game(core, 0, "value", policy_net, False, 0.999, setup_weight=10.0):
        # each seat places 2 settlements and 2 roads before the first roll, and moves many more times after
        assert (weight == 10.0).sum() == 4 and (weight == 1.0).sum() == len(weight) - 4
    il.train(rounds=1, games=1, keep=1, epochs=1, trading=False, setup_weight=5.0, ckpt_dir=str(tmp_path))
    assert torch.load(tmp_path / "iter_0000.pt", weights_only=False)["setup_weight"] == 5.0


def test_rq2_spot_head_checkpoints_round_trip_shared_and_independent():
    """train_rq2.py with --spot-head: a train.py-format checkpoint loads into independent and shared networks, the
    shared one acts as agent 0 on every seat, and exporting gives back train.py's format."""
    from catan_env import SpotHead
    from train_rq2 import agent_params, export_policy, import_policy
    core = CatanCore(CatanConfig(trading=False, spot_features=True))
    torch.manual_seed(0)
    mlp = lambda shared: MultiAgentMLP(n_agent_inputs=core.obs_dim, n_agent_outputs=core.n_actions, n_agents=4,
                                       centralised=False, share_params=shared, depth=2, num_cells=16)
    src = SpotHead(mlp(False), core)
    with torch.no_grad():
        src.w2.normal_()
    sd = src.state_dict()
    game = core.new_game(3)
    rng = np.random.default_rng(0)
    for _ in range(9):
        core.apply(game, core.current_agent(game), int(rng.choice(core.legal_indices(game))))
    obs = torch.as_tensor(np.stack([core.observation(game, i) for i in range(4)]))
    with torch.no_grad():
        for shared in (False, True):
            net = SpotHead(mlp(shared), core, share_params=shared)
            net.load_state_dict(import_policy(sd, shared, net))
            out = export_policy(net, shared, 4)
            assert out.keys() == sd.keys() and all(out[k].shape == sd[k].shape for k in sd)
            assert len(agent_params(net)) == 9  # 3 MLP layers x (weight, bias) + the spot scorer's w1, b1, w2
            for i in range(4):  # seat i's observation through this network vs the source's agent (0 when shared)
                a = 0 if shared else i
                assert torch.allclose(net(obs)[i], src(obs[i].expand(4, -1))[a], atol=1e-5)
            if shared:
                assert all(torch.equal(out[k][0], out[k][3]) for k in ("w1", "b1", "w2", "mlp.params.0.weight"))
