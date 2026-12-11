#!/usr/bin/env bash
# Vocabulary repair (native/vocab_repair: no pretokenization, minimum-token encoding) on the
# FineWeb-Edu setup of scripts/fineweb_vocab_remote.sh: one growth run writes a snapshot at every
# size, a repair (swap) job starts on each snapshot as it appears (niced so growth keeps the cores),
# then every snapshot is evaluated.
#
#     SWAP_ROUNDS=60 bash scripts/repair_remote.sh
set -uo pipefail
cd "$(dirname "$0")/.."
GRID=${GRID:-4096,8192,16384,32768,65536,131072,262144,524288,1048576}
TEXT=${TEXT:-data/fineweb/train.txt}
ROUNDS=${SWAP_ROUNDS:-60}
OUT=data/fineweb/tok/full/repair
export RP_PROP=${RP_PROP:-0.1} RP_GAIN=${RP_GAIN:-0.5} RP_OPT=${RP_OPT:-0.5} RP_SWAP=${RP_SWAP:-0.05}
B=native/vocab_repair/target/release/vocab_repair
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [ ! -f data/fineweb/val.json ]; then
  mkdir -p /work/fw
  for f in 000_00000 013_00000; do
    until curl -sfL --retry 5 -o /work/fw/$f.parquet \
      "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/$f.parquet"; do sleep 10; done
  done
  python experiments/fineweb_prep.py /work/fw
fi
mkdir -p $OUT logs
log "grow"
$B grow $TEXT $OUT $GRID > logs/repair_grow.log 2>&1 &
GROW=$!
started=""
while true; do
  for V in ${GRID//,/ }; do
    if [ -f $OUT/grow_$V.json ] && [[ " $started " != *" $V "* ]]; then
      started="$started $V"
      log "swap $V"
      (RAYON_NUM_THREADS=24 nice -n 10 $B swap $TEXT $OUT/grow_$V.json $OUT/repair_$V.json $ROUNDS \
        > logs/repair_swap_$V.log 2>&1; log "swap $V done: $(tail -1 logs/repair_swap_$V.log)") &
    fi
  done
  # grow finished (or died) and every existing snapshot has its swap job: stop launching
  if ! kill -0 $GROW 2>/dev/null; then
    pending=0
    for V in ${GRID//,/ }; do [ -f $OUT/grow_$V.json ] && [[ " $started " != *" $V "* ]] && pending=1; done
    [ $pending = 0 ] && break
  fi
  sleep 20
  tail -1 logs/repair_grow.log | cut -c1-160
done
wait
log "eval"
GRID=$GRID python - <<'EOF'
import json, os, subprocess
res = {}
for kind, name in (("grow", "repair_grow"), ("repair", "repair")):
    for V in map(int, os.environ["GRID"].split(",")):
        p = f"data/fineweb/tok/full/repair/{kind}_{V}.json"
        if os.path.exists(p):
            r = json.loads(subprocess.run(["native/vocab_repair/target/release/vocab_repair", "eval", p,
                                           "data/fineweb/val.json"], capture_output=True, text=True).stdout)
            res.setdefault(name, {})[str(V)] = r
            print(name, V, round(r["bytes_per_token"], 4), "lossless failures", r["lossless_failures"], flush=True)
json.dump(res, open("results/fineweb_repair_full.json", "w"), indent=1)
EOF
log "finished"
if [ "${SERVE:-0}" = 1 ]; then
  out=/work/out; mkdir -p $out
  tar czf $out/repair_tokenizers.tar.gz -C data/fineweb/tok/full repair
  tar czf $out/repair_logs.tar.gz logs
  cp results/fineweb_repair_full.json $out/
  (cd $out && sha256sum * > SHA256SUMS && nohup python -m http.server 8000 > /dev/null 2>&1 &)
  curl -sfL -o /usr/local/bin/cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared
  nohup cloudflared tunnel --no-autoupdate --url http://localhost:8000 > /work/cloudflared.log 2>&1 &
  until grep -q -o 'https://[a-z0-9-]*\.trycloudflare\.com' /work/cloudflared.log; do sleep 2; done
  echo "TUNNEL_URL $(grep -m1 -o 'https://[a-z0-9-]*\.trycloudflare\.com' /work/cloudflared.log)"
  cat $out/SHA256SUMS
fi
