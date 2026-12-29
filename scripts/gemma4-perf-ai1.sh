#!/bin/sh
# Performance test: ONE rustingstrata instance (the branch build) with the full gemma4 26B
# in jail ai1 on the MI50. Stops the main service for the duration, runs the benches,
# restores the main service. Self-restoring even on failure (trap).
#
# Usage: sh gemma4-perf-ai1.sh [BENCH_ARGS...]
#   BENCH_ARGS e.g. "--ctx 8192 --chunk 1024"; default bench set below.
set -eu

JID=6
JROOT=/data900/sylve/jails/110
HOST=denis@192.168.0.10
BIN=/root/RustingStrata/target/release/rustingstrata
MODEL=/usr/local/models/gemma4/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
PORT=8080
KEY=sk-lokal
OUT=/data900/sylve/jails/110/tmp/rs_perf_$(date +%Y%m%d)

restore() {
    ssh "$HOST" "sudo -n jexec $JID sh -c 'pkill -f rustingstrata-perf 2>/dev/null; true'" || true
    ssh "$HOST" "sudo -n jexec $JID service rustingstrata start" || true
    echo "== main service restored =="
    ssh "$HOST" "curl -s http://192.168.0.35:8080/health" || true
    echo
}
trap restore EXIT

echo "== 0. stop the main service (free the whole GPU) =="
ssh "$HOST" "sudo -n jexec $JID service rustingstrata stop"

echo "== 1. copy the branch binary into the jail =="
scp -q "$BIN" "$HOST:$JROOT/usr/local/bin/rustingstrata-perf"

echo "== 2. start the perf instance (single, full model) =="
ssh "$HOST" "sudo -n jexec $JID sh -c '
    export STRATA_API_KEY=$KEY STRATA_VK_PRIORITY=high STRATA_VK_QSA_GATHER=8192
    mkdir -p $OUT
    /usr/local/bin/rustingstrata-perf serve \
        --model $MODEL \
        --addr 0.0.0.0:$PORT --backend vulkan --gpu \
        --vram-margin 1024 --ctx 131072 --parallel 1 --no-webui \
        --max-tokens 16384 > $OUT/server.log 2>&1 &
    echo \$! > $OUT/server.pid
'"

echo "== 3. wait for the model to load =="
ssh "$HOST" "sudo -n jexec $JID sh -c '
    for i in \$(seq 1 240); do
        s=\$(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:$PORT/health)
        [ \"\$s\" = 200 ] && { echo READY; exit 0; }
        sleep 5
    done
    echo TIMEOUT; tail -30 $OUT/server.log; exit 1
'"

echo "== 4. benches (pp512 / tg64, resident) =="
ssh "$HOST" "sudo -n jexec $JID sh -c '
    # short prompt prefill
    curl -s http://127.0.0.1:$PORT/v1/chat/completions -H \"Authorization: Bearer $KEY\" \
        -H \"Content-Type: application/json\" \
        -d \"{\\\"messages\\\":[{\\\"role\\\":\\\"user\\\",\\\"content\\\":\\\"The capital of France is\\\"}],\\\"temperature\\\":0,\\\"max_tokens\\\":64,\\\"stream\\\":false,\\\"timings_per_token\\\":true}\" \
        -o $OUT/pp512.json
    head -c 600 $OUT/pp512.json; echo
'"

echo "== 5. results in $OUT =="
ssh "$HOST" "sudo -n ls -la $OUT"
echo DONE
