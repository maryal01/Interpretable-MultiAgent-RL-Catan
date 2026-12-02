#!/usr/bin/env bash
# Fetch Catanatron's web UI at the commit catan-marl pins, swap in our home page and resource colours, install it.
#   demo/setup_ui.sh [DIR]        (default DIR: ~/.catan-demo/catanatron; keep it out of iCloud-synced folders)
# Then: cd DIR/ui && npm start            (http://localhost:3000, talks to the API at http://localhost:5001)
#   or: CTRON_API_URL=https://<api host> npm run build   (static site in DIR/ui/dist)
set -euo pipefail
COMMIT=ecf931181b9a65bb4116a2153fb78c16f1438e00  # same as catanatron in pyproject.toml
DIR=${1:-$HOME/.catan-demo/catanatron}

if [ ! -d "$DIR/.git" ]; then
  git init -q "$DIR"
  git -C "$DIR" remote add origin https://github.com/bcollazo/catanatron.git
fi
git -C "$DIR" fetch -q --depth 1 origin "$COMMIT"
git -C "$DIR" checkout -q --force FETCH_HEAD

# Our home page: 4 seats (our agent, human, value / weighted-random / victory-point bots) and Start; the map and
# rules are fixed to our agent's training rules.
HERE="$(cd "$(dirname "$0")" && pwd)/ui"
SRC="$DIR/ui/src"
for f in pages/HomePage.tsx pages/Board.scss components/PlayerStateBox.scss variables.scss utils/promptUtils.ts \
         assets/tile_wood.svg; do
  [ -f "$SRC/$f" ] || { echo "$SRC/$f not found: Catanatron's UI layout changed" >&2; exit 1; }
done
cp "$HERE/HomePage.tsx" "$SRC/pages/HomePage.tsx"
# The game log says "AGENT ..." for our agent's seats (agent_colors, added by demo/server.py), "BOT ..." for the others.
sed -i.bak 's/const player = botColors.includes(action\[0\]) ? "BOT" : "YOU";/const agentColors = (gameState as unknown as { agent_colors?: string[] }).agent_colors ?? [];\
  const player = agentColors.includes(action[0]) ? "AGENT" : botColors.includes(action[0]) ? "BOT" : "YOU";/' \
  "$SRC/utils/promptUtils.ts"
rm -f "$SRC/utils/promptUtils.ts.bak"
grep -q '? "AGENT" : botColors' "$SRC/utils/promptUtils.ts" || { echo "could not relabel the game log" >&2; exit 1; }

# Natural resource colours: our tiles (demo/ui/make_tiles.py) and matching resource cards and number tokens.
cp "$HERE"/assets/tile_*.svg "$SRC/assets/"
sed -i.bak \
  -e 's/^\$wood: .*/$wood: #3f7d3a;/' \
  -e 's/^\$brick: .*/$brick: #b5562f;/' \
  -e 's/^\$wheat: .*/$wheat: #e3b23c;/' \
  -e 's/^\$sheep: .*/$sheep: #9cc95a;/' \
  -e 's/^\$darker-sheep: .*/$darker-sheep: #8ab84b;/' \
  -e 's/^\$ore: .*/$ore: #7d8590;/' \
  "$SRC/variables.scss"
rm -f "$SRC/variables.scss.bak"
cat >> "$SRC/pages/Board.scss" <<'CSS'

// demo: cream number tokens (red 6 and 8) and port labels readable on light tiles
.tile .MuiPaper-elevation3.number-token { background: #f7f0de; color: #2b2a27; }
.tile .number-token.number-token-red { color: #c0392b; }
.port { color: white; text-shadow: 0 0 3px #000, 0 0 6px #000; }
CSS
cat >> "$SRC/components/PlayerStateBox.scss" <<'CSS'

// demo: resource cards filled with their resource colour, not just outlined
.resource-cards .wood-cards div, .resource-cards .brick-cards div, .resource-cards .ore-cards div {
  background: transparent; color: white; box-shadow: none;
}
.resource-cards .wheat-cards div, .resource-cards .sheep-cards div {
  background: transparent; color: #2b2a27; box-shadow: none;
}
CSS

cd "$DIR/ui"
[ -d node_modules ] || npm ci --no-audit --no-fund
echo "UI ready in $DIR/ui"
