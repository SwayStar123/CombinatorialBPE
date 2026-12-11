#!/usr/bin/env bash
# The whole FineWeb vocabulary-scaling run (experiments/fineweb_vocab.py) on one large CPU box,
# training every (method, size) in parallel. Prints progress and, at the end, the results JSON
# between RESULTS_BEGIN / RESULTS_END lines (for machines reachable only through their logs).
#
#     bash scripts/fineweb_vocab_remote.sh [PARALLEL_JOBS]
#
# VARIANTS="f:rules ..." (e.g. "0.9:cap4,colon 0.9:whole") trains and evaluates only those stage-2
# rule variants of superbpe and supercbpe (plus BPE, which SuperBPE's stage 1 needs), on the full grid.
# BASE (default bpe,cbpe; bpe with VARIANTS) and SUPER (default "superbpe supercbpe") pick the methods;
# FRESH=1 starts from an empty results file (else sizes already in the committed results are skipped).
# Without VARIANTS the super methods are trained with the default rules (digits).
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
[ "${FRESH:-0}" = 1 ] && rm -f results/fineweb_vocab_full.json
SUPER=${SUPER:-superbpe supercbpe}
log "count"
python experiments/fineweb_vocab.py count --tag full --text data/fineweb/train.txt --rules none 2>&1 | grep -v "^  "
# digits join phrases (the default rule): separate chunk / phrase counts
python experiments/fineweb_vocab.py count --tag full --text data/fineweb/train.txt --rules digits 2>&1 | grep -v "^  "
log "bpe, restricted cbpe, shared pass 1"
python experiments/fineweb_vocab.py pass1 --tag full --sizes $GRID --vmax $VMAX
if [ -n "${VARIANTS:-}" ]; then BASE=${BASE:-bpe}; else BASE=${BASE:-bpe,cbpe}; fi
python experiments/fineweb_vocab.py train --tag full --sizes $GRID --vmax $VMAX --methods $BASE 2>&1 | grep -E "V=|trained|WARN|Error"

# one job per (method, transition, size), largest first
mkdir -p logs
jobs=()
for V in 1048576 524288 262144 131072 65536 32768 16384 8192 4096; do
  if [ -n "${VARIANTS:-}" ]; then
    for v in $VARIANTS; do for m in $SUPER; do jobs+=("$m ${v%%:*} $V ${v#*:}"); done; done
    continue
  fi
  jobs+=("superbpe 0.9 $V" "supercbpe 0.9 $V" "supercbpe 1.0 $V")
  [ $V -ge 8192 ] && [ $V -le 524288 ] && jobs+=("superbpe 0.5 $V" "supercbpe 0.5 $V")
done
log "training ${#jobs[@]} jobs, $P at a time"
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c '
  m=$0; f=$1; V=$2; r=${3:-}
  L=logs/${m}_${f}_${r//,/-}_${V}.log
  python experiments/fineweb_vocab.py train --tag full --sizes $V --vmax '"$VMAX"' --methods $m --f $f --rules "${r:-digits}" > $L 2>&1
  echo "[$(date +%H:%M:%S)] done $m f=$f rules=$r V=$V rc=$? $(grep -E "V=$V" $L | cut -c1-160)"'

log "eval"
python experiments/fineweb_vocab.py eval --tag full --sizes $GRID --methods $BASE 2>&1 | grep "V="
for v in ${VARIANTS:-}; do
  python experiments/fineweb_vocab.py eval --tag full --sizes $GRID --methods ${SUPER// /,} --f ${v%%:*} --rules ${v#*:} 2>&1 | grep "V="
done
[ -z "${VARIANTS:-}" ] && for f in 0.9 0.5; do
  python experiments/fineweb_vocab.py eval --tag full --sizes $GRID --methods superbpe,supercbpe --f $f 2>&1 | grep "V="
done
[ -z "${VARIANTS:-}" ] && python experiments/fineweb_vocab.py eval --tag full --sizes $GRID --methods supercbpe --f 1.0 2>&1 | grep "V="
echo RESULTS_BEGIN
python -c "import json; print(json.dumps(json.load(open('results/fineweb_vocab_full.json'))))"
echo RESULTS_END
log "finished"

# SERVE=1: pack the tokenizers, results and logs, and serve them through a temporary Cloudflare
# quick tunnel (for boxes reachable only through their logs); the URL is printed as TUNNEL_URL
if [ "${SERVE:-0}" = 1 ]; then
  out=/work/out; mkdir -p $out
  tar czf $out/fineweb_tokenizers.tar.gz -C data/fineweb/tok full
  tar czf $out/fineweb_logs.tar.gz logs
  cp results/fineweb_vocab_full.json $out/
  (cd $out && sha256sum * > SHA256SUMS && ls -la && nohup python -m http.server 8000 > /dev/null 2>&1 &)
  curl -sfL -o /usr/local/bin/cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared
  nohup cloudflared tunnel --no-autoupdate --url http://localhost:8000 > /work/cloudflared.log 2>&1 &
  until grep -q -o 'https://[a-z0-9-]*\.trycloudflare\.com' /work/cloudflared.log; do sleep 2; done
  echo "TUNNEL_URL $(grep -m1 -o 'https://[a-z0-9-]*\.trycloudflare\.com' /work/cloudflared.log)"
  cat $out/SHA256SUMS
fi
