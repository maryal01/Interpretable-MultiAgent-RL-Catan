#!/usr/bin/env bash
# Run the demo on this computer: game server on http://localhost:5001, UI on http://localhost:3000. Ctrl-C stops both.
#   PY=/path/to/python demo/run_local.sh     (a Python with demo/requirements.txt installed; default: python3)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
UI_DIR=${UI_DIR:-$HOME/.catan-demo/catanatron}
[ -d "$UI_DIR/ui/node_modules" ] || demo/setup_ui.sh "$UI_DIR"

"$PY" demo/server.py &
API=$!
trap 'kill $API 2>/dev/null' EXIT
until curl -s -o /dev/null http://localhost:5001/api/players; do
  kill -0 $API 2>/dev/null || { echo "the game server did not start" >&2; exit 1; }
  sleep 1
done
echo "Game server ready. Open http://localhost:3000"
cd "$UI_DIR/ui" && npm start -- --port 3000 --strictPort --host 127.0.0.1
