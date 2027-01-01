#!/bin/sh
# The standard test window inside the ai1 jail (prod + GPU): benchmark runs
# with automatic prod restore. Start it via docs/scripts/ai1_run.sh.
#
# Env:
#   TAG      log label                (default: test)
#   RUNS     comma list par:mtp|par:nomtp[:promptfile]
#            (promptfile: a file in /tmp/g4p, default prompt.txt; the log and
#            bench-output names carry the mode and the prompt's stem, so no
#            two runs overwrite each other)
#   GEN      tokens per request       (default: 256)
#   PROFILE  1 = STRATA_VK_PROF + HOSTTIME, per-kernel dump after each run
#   BIN      server binary            (default: /tmp/g4p/rustingstrata.e)
#   MODEL/AUX/PORT/STRATA_G4_CHUNK/STRATA_API_KEY overridable too.
#
# Guarantees:
#   - prechecks run BEFORE prod is stopped (binary, g4bench, prompt);
#   - prod is stopped once at window start and restored on trap EXIT,
#     whatever the exit path is; after restore: status + health + marker
#     /tmp/g4p_done;
#   - parallel prefill rule: for par>=2 both prefill_stream and min_pp must
#     be >= 150 tok/s, else the window ends early (prod still restored).
set -eu
export PATH=/sbin:/bin:/usr/sbin:/usr/bin:/usr/local/sbin:/usr/local/bin
export STRATA_API_KEY=${STRATA_API_KEY:-sk-g4bench}
export STRATA_G4_RESIDENT=1
export STRATA_G4_CHUNK=${STRATA_G4_CHUNK:-4096}
export STRATA_G4_MTP_STATS=1
TAG=${TAG:-test}
RUNS=${RUNS:-1:mtp}
GEN=${GEN:-256}
PROFILE=${PROFILE:-0}
BIN=${BIN:-/tmp/g4p/rustingstrata.e}
D=/tmp/g4p
MODEL=${MODEL:-/root/models/gemma-4-26B.gguf}
AUX=${AUX:-/root/models/mtp-gemma-4-26B-A4B-it-Q8_0.gguf}
PORT=${PORT:-8099}
if [ "$PROFILE" = 1 ]; then export STRATA_VK_PROF=1 STRATA_VK_HOSTTIME=1; fi
mkdir -p $D
log() { echo "[$(date +%H:%M:%S)] $*"; }

restore() {
  log "restore prod"
  service rustingstrata start || true
  sleep 5
  service rustingstrata status || true
  curl -s --max-time 5 http://127.0.0.1:8080/health | head -c 200 || true
  echo
  touch /tmp/g4p_done
}
trap 'restore' EXIT
trap 'exit 1' INT TERM HUP

# Prechecks before touching prod.
[ -x "$BIN" ] || { log "FATAL: no binary $BIN (ship it first: docs/scripts/ai1_ship.sh)"; exit 2; }
if [ ! -x "$D/g4bench" ]; then
  [ -f /tmp/g4bench.c ] || { log "FATAL: no /tmp/g4bench.c (ship it: docs/scripts/ai1_ship.sh)"; exit 2; }
  cc -O2 -pthread -o $D/g4bench /tmp/g4bench.c
fi
if [ ! -f "$D/prompt.txt" ]; then
  awk 'BEGIN{for(i=1;i<=1500;i++) printf "word%d mark%d ", i, i; printf "Now write a very long detailed continuous essay about the history of astronomy. Write at least one thousand words. Do not stop early."}' > $D/prompt.txt
fi
# Every RUNS entry's prompt file must exist before prod goes down.
for spec in $(echo "$RUNS" | tr ',' ' '); do
  pf=$(echo "$spec" | cut -d: -f3)
  [ -n "$pf" ] || pf=prompt.txt
  [ -f "$D/$pf" ] || { log "FATAL: no prompt file $D/$pf (RUNS entry $spec)"; exit 2; }
done

SPID=0
stop_srv() {
  if [ "$SPID" -ne 0 ] 2>/dev/null; then
    kill "$SPID" 2>/dev/null || true
    wait "$SPID" 2>/dev/null || true
    SPID=0
  fi
  for i in $(seq 1 30); do
    curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 || { log "port free"; return 0; }
    sleep 2
  done
  log "WARNING: port $PORT still busy"
}

# run_one par mtp pf   (mtp: "mtp" or "nomtp"; pf: prompt file in $D; rc 2 = prefill rule failed)
run_one() {
  par=$1; mtp=$2; pf=$3
  stem="_${mtp}"
  [ "$pf" = prompt.txt ] || stem="${stem}_${pf%.txt}"
  log "=== $TAG par=$par $mtp prompt=$pf gen=$GEN profile=$PROFILE ==="
  if [ "$mtp" = mtp ]; then
    "$BIN" serve --model "$MODEL" --mtp 1 --mtp-model "$AUX" --addr 127.0.0.1:$PORT --backend vulkan --gpu \
      --parallel $par --ctx 16384 --chunk 4096 --vram-margin 1024 --no-webui \
      > $D/${TAG}_p$par$stem.server.log 2>&1 &
  else
    "$BIN" serve --model "$MODEL" --addr 127.0.0.1:$PORT --backend vulkan --gpu \
      --parallel $par --ctx 16384 --chunk 4096 --vram-margin 1024 --no-webui \
      > $D/${TAG}_p$par$stem.server.log 2>&1 &
  fi
  SPID=$!
  ready=0
  for i in $(seq 1 120); do
    if curl -sf -H "Authorization: Bearer $STRATA_API_KEY" http://127.0.0.1:$PORT/health >/dev/null 2>&1; then ready=1; break; fi
    kill -0 "$SPID" 2>/dev/null || { log "server died, log tail:"; tail -20 $D/${TAG}_p$par$stem.server.log; break; }
    sleep 2
  done
  if [ "$ready" -ne 1 ]; then log "par=$par not ready, skipping"; stop_srv; return 1; fi
  log "ready par=$par"
  out=$($D/g4bench $PORT $par $D/$pf $GEN)
  echo "$out" | tee $D/${TAG}_p$par$stem.bench.out
  grep -E "mtp.*drafted" $D/${TAG}_p$par$stem.server.log | head -6 || true
  if [ "$PROFILE" = 1 ]; then
    grep -E "^prof |^vulkan prof|hosttime" $D/${TAG}_p$par$stem.server.log | head -45 || true
  fi
  pref=$(echo "$out" | sed -n 's/.*prefill_stream=\([0-9.]*\).*/\1/p')
  minpp=$(echo "$out" | sed -n 's/.*min_pp=\([0-9.]*\).*/\1/p')
  stop_srv
  if [ "$par" -ge 2 ]; then
    if awk "BEGIN{exit !((${pref:-0} < 150) || (${minpp:-0} < 150))}"; then
      log "STOP: parallel prefill below 150 tok/s (prefill_stream=${pref:-?}, min_pp=${minpp:-?})"
      return 2
    fi
  fi
  return 0
}

log "stop prod"
service rustingstrata stop || true
sleep 3

for spec in $(echo "$RUNS" | tr ',' ' '); do
  par=$(echo "$spec" | cut -d: -f1)
  mtp=$(echo "$spec" | cut -d: -f2)
  pf=$(echo "$spec" | cut -d: -f3)
  [ -n "$pf" ] || pf=prompt.txt
  rc=0
  run_one "$par" "$mtp" "$pf" || rc=$?
  if [ "$rc" -eq 2 ]; then log "window ended early (prefill rule)"; break; fi
  if [ "$rc" -ne 0 ]; then log "run $spec failed (rc=$rc), continuing"; fi
done
log "ALL DONE $TAG"