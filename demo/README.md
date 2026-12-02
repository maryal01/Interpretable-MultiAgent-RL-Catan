# Web demo: play Catan against our agent

Catanatron's web UI with our trained agent as a seat option. The home screen is just the 4 seats and Start; each seat
is **RL agent (ours)**, **Human**, **Value Function** (the value bot), **Weighted Random** or **Victory Point**.

- With a Human seat the game waits for you on your turns (click **Spectating** at the top left to switch to
  **Playing as …**, then click the board). The UI allows one Human per game.
- With only bots the game plays itself, one move every 0.3 s, so you can watch it.

The agent is `demo/agent.pt`: checkpoint `spothead_notrade_stage1ext5_s0/iter_0499.pt`, the best finished model on
2026-12-02 (5.60 VP and 27.7% wins against 3 value bots over 4000 paired games; through this demo's wrapper:
5.66 ± 0.24 VP and 30.0% ± 5.8 wins in 240 games).

## Rules

The agent only knows the rules it trained with, so every game uses them. The server enforces them whatever a request
asks, and the home page has no settings for them:

| Rule | Demo | Why |
|---|---|---|
| Players | always 4 | its observation is built for 4 seats |
| Map | BASE (19 tiles, a new random layout each game) | trained on BASE only |
| Points to win | 8 | trained to 8 |
| Discard limit / robber | 7 / normal robber | trained that way |
| Development cards | none | trained without them |
| Trading | bank and port trades only | Catanatron's bots never offer player trades and the UI has no screen for them; this agent was trained without player trades |

Only one seat can be Human (Catanatron's UI shows one player's view).

## Run it on your computer

```bash
python3 -m venv --system-site-packages ~/.venvs/catan-demo      # once: Python with torch + catan_env deps
~/.venvs/catan-demo/bin/pip install flask flask_cors flask_sqlalchemy gunicorn
PY=~/.venvs/catan-demo/bin/python demo/run_local.sh               # then open http://localhost:3000
```

`run_local.sh` fetches the UI on first use (`demo/setup_ui.sh`, into `~/.catan-demo/`, outside iCloud) and swaps in
our home page (`demo/ui/HomePage.tsx`), then starts the game server (port 5001) and the UI (port 3000). Ctrl-C stops
both. After editing `demo/ui/HomePage.tsx`, rerun `demo/setup_ui.sh`.
Games are kept in `~/.catan-demo/games.db`.

## Host it on Render

1. Push this branch to GitHub.
2. Render → **New → Blueprint** → pick the repository and this branch. `render.yaml` creates two services:
   - `catan-demo-api`: the game server (Python, free plan; it peaks around 330 MB of the 512 MB).
   - `catan-demo-ui`: the UI as a static site. When asked for `CTRON_API_URL`, enter the API's public URL, e.g.
     `https://catan-demo-api.onrender.com` (shown on the API service's page; redeploy the UI if you change it).
3. Open the UI service's URL.

Free-plan limits: the server sleeps after 15 minutes without visitors (the first request then takes about a minute),
its CPU is slow (bot moves take longer), and saved games are lost when it restarts.

## Use another checkpoint

```bash
python demo/export_agent.py ../project/checkpoints/<run>/iter_0499.pt --note "where it came from, its score"
```

This writes `demo/agent.pt` (policy only). The checkpoint must be a 4-player, no-trading checkpoint; spot features and
the spot head are read from it. Or point `DEMO_AGENT=/path/to/checkpoint.pt` at one without copying it.

## Files

- `rl_player.py`: the agent as a Catanatron `Player` (same observation, legal-move mask and greedy choice as `evaluate.py`).
- `server.py`: Catanatron's Flask server plus the agent, the 5 seat types, the training rules, the 4-player check, and
  a guard so the server never moves for a human.
- `ui/HomePage.tsx`: the simplified home page (4 seat dropdowns and Start).
- `ui/make_tiles.py` → `ui/assets/tile_*.svg`: board tiles in natural resource colours (forest, brick, pasture, wheat,
  mountains, desert, sea). `setup_ui.sh` installs them and gives the resource cards and number tokens matching colours.
- `setup_ui.sh`, `run_local.sh`, `export_agent.py`, `requirements.txt`; `../render.yaml` for Render.
