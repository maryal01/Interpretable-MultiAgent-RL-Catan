#!/usr/bin/env bash
# Fetch Catanatron's web UI at the commit catan-marl pins, swap in our simplified home page, install it.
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
PAGE="$DIR/ui/src/pages/HomePage.tsx"
[ -f "$PAGE" ] || { echo "$PAGE not found: Catanatron's UI layout changed" >&2; exit 1; }
cp "$(cd "$(dirname "$0")" && pwd)/ui/HomePage.tsx" "$PAGE"

cd "$DIR/ui"
npm ci --no-audit --no-fund
echo "UI ready in $DIR/ui"
