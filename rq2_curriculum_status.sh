#!/usr/bin/env bash
# Progress of run_rq2_curriculum_pilot.sh / run_rq2_curriculum.sh:
#   ./rq2_curriculum_status.sh            (or: watch -n 60 ./rq2_curriculum_status.sh)
#   ROOT=results/rq2_curriculum ITERS=500 ./rq2_curriculum_status.sh   for the full grid
cd "$(dirname "$0")"
ROOT=${ROOT:-results/rq2_curriculum_pilot}
ITERS=${ITERS:-200}
PY=${PY:-../.venv/bin/python}

echo "== $(date '+%F %T')   $ROOT"
log=${ROOT}.log
[[ -f $log ]] && { echo "-- pipeline (last steps)"; grep -a "^20" "$log" | tail -3; }

echo "-- training: iterations done / $ITERS, current stage, last 10 iterations (win rate vs bots, trades/iter), sec/iter"
$PY - "$ROOT" "$ITERS" 2>/dev/null <<'EOF'
import json, sys
from pathlib import Path
root, iters = Path(sys.argv[1]), int(sys.argv[2])
done = total = 0
for setting in ("simple", "trade"):
    for d in sorted((root / setting / "runs").glob("*_s*")):
        total += 1
        recs = [json.loads(l) for l in open(d / "log.jsonl")] if (d / "log.jsonl").exists() else []
        n = len(recs)
        done += n >= iters
        err = "  ERROR - see logs/" if "Traceback" in (root / setting / "logs" / f"{d.name}.log").read_text(errors="ignore") else ""
        if not recs:
            print(f"  {setting:<7}{d.name:<16}{0:>4}/{iters}  starting{err}"); continue
        last = recs[-10:]
        sg = sum(sum(r["learner_games"]) for r in last)
        wr = sum(sum(r["learner_wins"]) for r in last) / sg if sg else float("nan")
        trades = sum(r["trades"] for r in last) / len(last)
        mtime = (d / "log.jsonl").stat().st_mtime
        first = (d / "args.json").stat().st_mtime
        spi = (mtime - first) / n
        eta = (iters - n) * spi / 60
        print(f"  {setting:<7}{d.name:<16}{n:>4}/{iters}  {last[-1]['bot']}:{last[-1]['n_bots']:<3}"
              f" win {wr:.2f}  trades {trades:6.1f}  {spi:5.1f}s/it  ~{eta:4.0f} min left{err}")
print(f"  {done} of {total} started runs finished")
EOF

for setting in selfplay simple trade; do
  f=$ROOT/$setting/eval.csv
  [[ -f $f ]] && echo "-- evaluated checkpoints ($setting): $(( ($(wc -l < "$f") - 1) / 4 ))"
done
[[ -f $ROOT/comparison.txt ]] && echo "-- DONE: results in $ROOT/comparison.txt"
echo "-- processes: $(ps -axo command | grep -cE '^[^ ]*python[^ ]* train_rq2_(curriculum|sac).py') training, $(ps -axo command | grep -cE '^[^ ]*python[^ ]* (rq2_eval|profile_policies|plot_rq2).py') eval/profile/plot"
pgrep -q caffeinate && echo "-- caffeinate: on (idle sleep prevented)" || echo "-- caffeinate: off"
pmset -g batt | head -1 | grep -q Battery && echo "-- WARNING: on battery; plug in and keep the lid open or the Mac may sleep"
exit 0
