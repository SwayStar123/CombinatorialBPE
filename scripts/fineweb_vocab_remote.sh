#!/usr/bin/env bash
# The whole FineWeb vocabulary-scaling run (experiments/fineweb_vocab.py) on one large CPU box,
# training every (method, size) in parallel. Prints progress and, at the end, the results JSON
# between RESULTS_BEGIN / RESULTS_END lines (for machines reachable only through their logs).
#
#     bash scripts/fineweb_vocab_remote.sh [PARALLEL_JOBS]
set -uo pipefail
cd "$(dirname "$0")/.."
P=${1:-16}
GRID=4096,8192,16384,32768,65536,131072,262144,524288,1048576
VMAX=1048576
export PYTHONUNBUFFERED=1
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [ ! -f data/fineweb/val.json ]; then
  mkdir -p /work/fw
  for f in 000_00000 013_00000; do
    until curl -sfL --retry 5 -o /work/fw/$f.parquet \
      "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/$f.parquet"; do sleep 10; done
  done
  python experiments/fineweb_prep.py /work/fw
fi
log "count"
python experiments/fineweb_vocab.py count --tag full --text data/fineweb/train.txt 2>&1 | grep -v "^  "
log "bpe, restricted cbpe, shared pass 1"
python experiments/fineweb_vocab.py pass1 --tag full --sizes $GRID --vmax $VMAX
python experiments/fineweb_vocab.py train --tag full --sizes $GRID --vmax $VMAX --methods bpe,cbpe 2>&1 | grep -E "V=|trained|WARN|Error"

# one job per (method, transition, size), largest first
mkdir -p logs
jobs=()
for V in 1048576 524288 262144 131072 65536 32768 16384 8192 4096; do
  jobs+=("superbpe 0.9 $V" "supercbpe 0.9 $V" "supercbpe 1.0 $V")
  [ $V -ge 8192 ] && [ $V -le 524288 ] && jobs+=("superbpe 0.5 $V" "supercbpe 0.5 $V")
done
log "training ${#jobs[@]} jobs, $P at a time"
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c '
  m=$0; f=$1; V=$2
  python experiments/fineweb_vocab.py train --tag full --sizes $V --vmax '"$VMAX"' --methods $m --f $f > logs/${m}_${f}_${V}.log 2>&1
  echo "[$(date +%H:%M:%S)] done $m f=$f V=$V rc=$? $(grep -E "V=$V" logs/${m}_${f}_${V}.log | cut -c1-160)"'

log "eval"
python experiments/fineweb_vocab.py eval --tag full --sizes $GRID --methods bpe,cbpe 2>&1 | grep "V="
for f in 0.9 0.5; do
  python experiments/fineweb_vocab.py eval --tag full --sizes $GRID --methods superbpe,supercbpe --f $f 2>&1 | grep "V="
done
python experiments/fineweb_vocab.py eval --tag full --sizes $GRID --methods supercbpe --f 1.0 2>&1 | grep "V="
echo RESULTS_BEGIN
python -c "import json; print(json.dumps(json.load(open('results/fineweb_vocab_full.json'))))"
echo RESULTS_END
log "finished"
