#!/bin/sh
# Phase 6 bench matrix on v1.9.1: gemma4 26B host path (Runner::Own / Runner::OwnPar) on the
# MI50 in jail ai1, plus the Qwen4 regression check. `STRATA_G4_RESIDENT` is deliberately not
# set: the resident GPU path is single-slot and is benchmarked separately (`--parallel 1`).
# ONE instance at a time; the main service is stopped for the duration and restored on every
# exit path (trap). Self-restoring.
#
# Matrix: parallel 1/2/4 x MTP off/k=1; per config: pp512, pp4096 (prefill rate), tg64, tg128
# (decode rate; for parallel > 1 the tg bench runs that many concurrent requests and reports
# per-request and aggregate rates). Prompts are word-filled ("the " repeated) with a unique
# marker at the front of every run, so no two prompts in one instance share a prefix and the
# scheduler's prefix-reuse cannot skew a measurement; the timings block reports the real
# prompt_n, so the "512"/"4096" labels are approximate.
#
# Note on ssh: `ssh host cmd a b` re-tokenizes its arguments in the remote shell, so empty or
# space-containing arguments do not survive. The shared values go into /tmp/rs-bench-vars in
# the jail (sourced by every remote script); the per-call arguments are single simple tokens.
#
# Usage: sh gemma4-bench-ai1.sh
set -eu

JID=6
JROOT=/data900/sylve/jails/110
HOST=denis@192.168.0.10
BIN=/root/RustingStrata/target/release/rustingstrata
BIN_JAIL=/tmp/rustingstrata-bench
MODEL=/usr/local/models/gemma4/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
HEAD=/usr/local/models/gemma4/mtp-gemma-4-26B-A4B-it-Q8_0.gguf
PORT=8080
KEY=sk-lokal
OUT=/tmp/rs_bench_$(date +%Y%m%d_%H%M)   # inside the jail
CTX=8192

restore() {
    # Same port-conflict guard as gemma4-perf-ai1.sh: the bench instance unloads the
    # model gracefully on SIGTERM, so wait for it to be fully gone before starting the
    # main service, then poll health until it reports ok. The bracket in the pgrep
    # pattern keeps the jexec command line itself from matching.
    ssh "$HOST" "sudo -n jexec $JID sh -c 'kill \$(cat /tmp/rs-bench.pid) 2>/dev/null; pkill -f rustingstrata-bench 2>/dev/null; true'" || true
    i=0
    while [ $i -lt 90 ]; do
        ssh "$HOST" "sudo -n jexec $JID pgrep -f 'rustingstrata[-]bench'" > /dev/null || break
        sleep 2
        i=$((i+1))
    done
    ssh "$HOST" "sudo -n jexec $JID service rustingstrata start" || true
    echo "== main service restored =="
    i=0
    while [ $i -lt 90 ]; do
        h=$(ssh "$HOST" "curl -s http://192.168.0.35:8080/health" || true)
        case "$h" in *'"status":"ok"'*) echo "$h"; return 0 ;; esac
        sleep 5
        i=$((i+1))
    done
    echo "health not ok after waiting: $h"
}
trap restore EXIT

echo "== 0. stop the main service (free the whole GPU) =="
ssh "$HOST" "sudo -n jexec $JID service rustingstrata stop"

echo "== 1. copy the branch binary into the jail (tmp, the proven-writable spot) =="
scp -q "$BIN" "$HOST:$JROOT/tmp/rustingstrata-bench"
ssh "$HOST" sudo -n chmod 755 "$JROOT/tmp/rustingstrata-bench"

echo "== 2. the vars file, the output dir and the prompt bodies in the jail =="
ssh "$HOST" sudo -n jexec "$JID" sh -s "$OUT" "$BIN_JAIL" "$PORT" "$KEY" "$MODEL" "$HEAD" "$CTX" <<'EOF'
{
    echo "out=$1"; echo "bin=$2"; echo "port=$3"; echo "key=$4"
    echo "model=$5"; echo "head=$6"; echo "ctx=$7"
} > /tmp/rs-bench-vars
. /tmp/rs-bench-vars
mkdir -p "$out"
awk 'BEGIN{for(i=0;i<500;i++) printf "the "; print ""}' > "$out/p512.txt"
awk 'BEGIN{for(i=0;i<4000;i++) printf "the "; print ""}' > "$out/p4096.txt"
ls -la "$out"
EOF

# start_instance <tag> <parallel> <mtp: 0|1>
start_instance() {
    tag=$1; par=$2; mtp=$3
    echo "== start instance: $tag (parallel $par, mtp $mtp) =="
    ssh "$HOST" sudo -n jexec "$JID" sh -s "$tag" "$par" "$mtp" <<'EOF'
. /tmp/rs-bench-vars
tag=$1; par=$2; mtp=$3
export STRATA_API_KEY=$key STRATA_VK_PRIORITY=high
mtpflag=""
[ "$mtp" = "1" ] && { export STRATA_G4_MTP_STATS=1; mtpflag="--mtp 1 --mtp-model $head"; }
# shellcheck disable=SC2086
$bin serve \
    --model "$model" \
    --addr "0.0.0.0:$port" --backend vulkan --gpu \
    --vram-margin 1024 --ctx "$ctx" --parallel "$par" --no-webui \
    --max-tokens 16384 \
    $mtpflag \
    > "$out/server-$tag.log" 2>&1 &
echo $! > /tmp/rs-bench.pid
EOF
    echo "== wait for health ($tag) =="
    ssh "$HOST" sudo -n jexec "$JID" sh -s "$tag" <<'EOF'
. /tmp/rs-bench-vars
tag=$1
for i in $(seq 1 240); do
    s=$(curl -s -o /dev/null -w %{http_code} "http://127.0.0.1:$port/health")
    [ "$s" = "200" ] && { echo READY; exit 0; }
    sleep 5
done
echo TIMEOUT; tail -30 "$out/server-$tag.log"; exit 1
EOF
}

stop_instance() {
    # sh -s via stdin: an inline sh -c '...' loses its quotes in the remote csh re-parse
    # and $(...) dies with "Неверное имя переменной" (this is what broke the 2026-12-30 run).
    ssh "$HOST" sudo -n jexec "$JID" sh -s <<'EOF'
kill $(cat /tmp/rs-bench.pid) 2>/dev/null
sleep 5
true
EOF
    echo "== wait for the port to free =="
    ssh "$HOST" sudo -n jexec "$JID" sh -s <<'EOF'
. /tmp/rs-bench-vars
for i in $(seq 1 24); do
    curl -s -o /dev/null --max-time 3 "http://127.0.0.1:$port/health" || { echo PORT-FREE; exit 0; }
    sleep 5
done
echo "port still up"; exit 1
EOF
}

# bench_config <tag> <parallel>
bench_config() {
    tag=$1; par=$2
    echo "== benches: $tag =="
    ssh "$HOST" sudo -n jexec "$JID" sh -s "$tag" "$par" <<'EOF'
. /tmp/rs-bench-vars
tag=$1; par=$2
ask() { # $1: content, $2: max_tokens, $3: out file
    curl -s "http://127.0.0.1:$port/v1/chat/completions" -H "Authorization: Bearer $key" \
        -H "Content-Type: application/json" \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"temperature\":0,\"max_tokens\":$2}" -o "$3"
}
grab() { # $1: file, $2: field
    sed -n "s/.*\"$2\":\([0-9.]*\).*/\1/p" "$1" | head -1
}
for f in p512 p4096; do
    # a unique marker at the front: no prompt shares a prefix with another in this instance
    printf "zz%s-%s " "$tag" "$f" > "$out/run_$f.txt"
    cat "$out/$f.txt" >> "$out/run_$f.txt"
    ask "$(cat "$out/run_$f.txt")" 1 "$out/pp_${f}_$tag.json"
    echo "$f: prompt_n=$(grab "$out/pp_${f}_$tag.json" prompt_n) prefill=$(grab "$out/pp_${f}_$tag.json" prompt_per_second) tok/s"
done
for n in 64 128; do
    t0=$(date +%s)
    i=1
    while [ "$i" -le "$par" ]; do
        # open-ended on purpose: an answer-with-a-number prompt makes gemma4 emit EOS
        # after 3 tokens ("391") and the decode rate ends up measured over nothing.
        ask "Write a long detailed story about a lighthouse keeper who finds a message in a bottle. Do not stop until you are told to." "$n" "$out/tg${n}_${i}_$tag.json" &
        i=$((i+1))
    done
    wait
    t1=$(date +%s)
    wall=$((t1-t0)); [ "$wall" -eq 0 ] && wall=1
    echo "tg$n ($par concurrent):"
    i=1; tot=0
    while [ "$i" -le "$par" ]; do
        pn=$(grab "$out/tg${n}_${i}_$tag.json" predicted_n)
        echo "  req$i: predicted_n=$pn rate=$(grab "$out/tg${n}_${i}_$tag.json" predicted_per_second) tok/s"
        tot=$((tot+pn))
        i=$((i+1))
    done
    # aggregate over the tokens actually generated (not the nominal par*n)
    echo "  wall: ${wall}s, aggregate: $(awk "BEGIN{printf \"%.1f\", $tot/$wall}") tok/s"
done
EOF
}

for par in 1 2 4; do
    for mtp in 0 1; do
        tag="p${par}m${mtp}"
        start_instance "$tag" "$par" "$mtp"
        bench_config "$tag" "$par"
        stop_instance
    done
done

echo "== MTP acceptance stats from the mtp runs =="
ssh "$HOST" sudo -n jexec "$JID" sh -s <<'EOF'
. /tmp/rs-bench-vars
grep -h "mtp:" "$out"/server-p*m1.log | head -40 || true
EOF

echo "== lossless: the same tg64 request under parallel 1/2/4, MTP off and on =="
ssh "$HOST" sudo -n jexec "$JID" sh -s <<'EOF'
. /tmp/rs-bench-vars
for m in 0 1; do
    for par in 1 2 4; do
        sed -n 's/.*"content":"\([^"]*\)".*/\1/p' "$out/tg64_1_p${par}m${m}.json" | head -1 > "$out/content_m${m}_p$par.txt"
    done
    if diff -q "$out/content_m${m}_p1.txt" "$out/content_m${m}_p2.txt" > /dev/null && diff -q "$out/content_m${m}_p1.txt" "$out/content_m${m}_p4.txt" > /dev/null; then
        echo "LOSSLESS (mtp=$m): identical under parallel 1/2/4"
    else
        echo "MISMATCH (mtp=$m)"
        for par in 1 2 4; do echo "--- p$par"; cat "$out/content_m${m}_p$par.txt"; echo; done
    fi
done
if diff -q "$out/content_m0_p1.txt" "$out/content_m1_p1.txt" > /dev/null && diff -q "$out/content_m0_p1.txt" "$out/content_m1_p4.txt" > /dev/null; then
    echo "LOSSLESS: MTP on == off (parallel 1 and parallel 4)"
else
    echo "MISMATCH: MTP changed the output"
    for f in content_m0_p1 content_m1_p1 content_m1_p4; do echo "--- $f"; cat "$out/$f.txt"; echo; done
fi
EOF

echo "== 3. Qwen4 regression: the branch binary with the production preset =="
ssh "$HOST" sudo -n jexec "$JID" sh -s <<'EOF'
. /tmp/rs-bench-vars
export STRATA_API_KEY=$key
$bin serve --preset /usr/local/etc/rustingstrata/preset.toml \
    > "$out/server-qwen4.log" 2>&1 &
echo $! > /tmp/rs-bench.pid
EOF
echo "== wait for the Qwen4 load =="
ssh "$HOST" sudo -n jexec "$JID" sh -s <<'EOF'
. /tmp/rs-bench-vars
for i in $(seq 1 240); do
    s=$(curl -s -o /dev/null -w %{http_code} "http://127.0.0.1:$port/health")
    [ "$s" = "200" ] && { echo READY; exit 0; }
    sleep 5
done
echo TIMEOUT; tail -30 "$out/server-qwen4.log"; exit 1
EOF
echo "== Qwen4 spot check + tg64 =="
ssh "$HOST" sudo -n jexec "$JID" sh -s <<'EOF'
. /tmp/rs-bench-vars
curl -s "http://127.0.0.1:$port/v1/chat/completions" -H "Authorization: Bearer $key" \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Name one prime number."}],"temperature":0,"max_tokens":64}' \
    -o "$out/qwen4_spot.json"
head -c 500 "$out/qwen4_spot.json"; echo
t0=$(date +%s)
curl -s "http://127.0.0.1:$port/v1/chat/completions" -H "Authorization: Bearer $key" \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Write a short poem about the sea."}],"temperature":0,"max_tokens":64}' \
    -o "$out/qwen4_tg64.json"
t1=$(date +%s)
echo "tg64: rate=$(sed -n 's/.*"predicted_per_second":\([0-9.]*\).*/\1/p' "$out/qwen4_tg64.json" | head -1) tok/s, wall $((t1-t0))s"
EOF
ssh "$HOST" sudo -n jexec "$JID" sh -s <<'EOF'
kill $(cat /tmp/rs-bench.pid) 2>/dev/null
true
EOF

echo "== 4. results in the jail: $OUT =="
ssh "$HOST" sudo -n jexec "$JID" sh -c "ls -la $OUT"
echo DONE