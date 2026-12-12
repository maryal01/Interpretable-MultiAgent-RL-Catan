"""Catanatron's web server with our agent added as a seat option ("RL agent (ours)" in the UI's player dropdown).

    python demo/server.py                      local, http://localhost:5001 (the UI's default API address)
    gunicorn -w 1 --threads 2 demo.server:app  hosted (one worker: a game's turns must see the same database)

Every game uses our agent's training rules, whatever a request asks: 4 players, the BASE map (random each game),
8 points to win, discard limit 7, normal robber, no development cards. Seats can be our agent, a human, or the value,
weighted-random and victory-point bots. Games are stored in DATABASE_URL (default: a SQLite file in ~/.catan-demo/);
games saved with other seat types before this restriction no longer load.
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # catan_env, runeval
if "DATABASE_URL" not in os.environ:
    db_dir = Path.home() / ".catan-demo"
    db_dir.mkdir(exist_ok=True)
    os.environ["DATABASE_URL"] = f"sqlite:///{db_dir / 'games.db'}"

import catanatron.web.api as api  # noqa: E402
from catanatron.game import Game  # noqa: E402
from catanatron.registry import REGISTRY  # noqa: E402
from catanatron.web import create_app  # noqa: E402
from catanatron.web.models import get_game_state  # noqa: E402
from flask import Response, abort, request  # noqa: E402

from demo.rl_player import RLAgent, model  # noqa: E402

REGISTRY.register("RL_AGENT", RLAgent, replace=True)
SEATS = ("RL_AGENT", "HUMAN", "F", "W", "VP")  # ours, human, value / weighted-random / victory-point bots
for key in list(REGISTRY):
    if key not in SEATS:
        del REGISTRY[key]

RULES = dict(vps_to_win=8, discard_limit=7, friendly_robber=False)  # CatanConfig / Catanatron defaults in training


class TrainingRulesGame(Game):
    """A new game under the training rules, with an empty development-card deck (CatanConfig.dev_cards=False)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **{**kwargs, **RULES})
        self.state.development_listdeck = []


def web_view(game, perspective=None):
    """Catanatron's game payload for the UI, plus the colours our agent plays (the game log calls them AGENT)."""
    view = _web_view(game, perspective)
    view["agent_colors"] = [p.color.value for p in game.state.players if isinstance(p, RLAgent)]
    return view


_build_map, _web_view = api.build_map, api.web_view
api.Game = TrainingRulesGame  # POST /api/games builds its game and map through these names
api.build_map = lambda _template: _build_map("BASE")
api.web_view = web_view
app = create_app()


@app.before_request
def four_players():
    if request.method == "POST" and request.path == "/api/games" and request.is_json and request.json:
        if len(request.json.get("players") or []) != 4:
            abort(400, description="Games have 4 players: our agent was trained on 4-player games.")
    return None


@app.before_request
def never_move_for_a_human():
    """The UI advances bot turns with an empty POST to /actions. React's dev mode can send one twice, and on a human's
    turn Catanatron would then move for the human (its fallback). Answer those with the unchanged game instead."""
    match = re.fullmatch(r"/api/games/([^/]+)/actions", request.path)
    if request.method != "POST" or not match or request.get_json(silent=True) not in (None, {}):
        return None
    game = get_game_state(match.group(1))
    if game is None or game.winning_color() is not None or game.state.current_player().is_bot:
        return None
    return Response(json.dumps(web_view(game, api._perspective(game))), status=200, mimetype="application/json")


model()  # load the network at startup, not on the first move

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5001)), threaded=False)
