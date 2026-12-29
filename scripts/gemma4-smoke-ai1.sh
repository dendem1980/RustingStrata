#!/bin/sh
# Smoke test: second rustingstrata instance in jail ai1 with the tiny gemma4 0.8B model,
# on the same MI50 as the main Qwen4-35B instance. Self-restoring: the test instance is
# killed at the end; the main instance is only touched if RAISE_MAIN_MARGIN=1 (brief restart
# with vram-margin 2048 to free VRAM for the test instance).
#
# Usage: sh gemma4-smoke-ai1.sh
set -eu

JID=6
JROOT=/data900/sylve/jails/110
HOST=denis@192.168.0.10
BIN=/root/RustingStrata/target/release/rustingstrata
TINY=/root/models/gemma-4-unified-0.8B-tiny.Q2_K.gguf
PORT=8081
KEY=sk-smoke-test-key-0123456789

# Self-restoring on any exit path (including a failure of an intermediate step): the test instance
# is killed and the copied binary and model leave the jail's tmp.
cleanup() {
    ssh "$HOST" "sudo -n jexec $JID sh -c 'kill \$(cat /tmp/rs-smoke.pid) 2>/dev/null; rm -f /tmp/rs-smoke.pid /tmp/rustingstrata-test /tmp/gemma-4-unified-0.8B-tiny.Q2_K.gguf'" || true
}
trap cleanup EXIT

echo "== 1. copy binary and model into the jail (via its tmp, denis-writable) =="
scp -q "$BIN" "$HOST:$JROOT/tmp/rustingstrata-test"
scp -q "$TINY" "$HOST:$JROOT/tmp/gemma-4-unified-0.8B-tiny.Q2_K.gguf"
ssh "$HOST" sudo -n chmod 755 "$JROOT/tmp/rustingstrata-test"

echo "== 2. optionally raise the main instance VRAM margin (brief restart) =="
if [ "${RAISE_MAIN_MARGIN:-0}" = "1" ]; then
    ssh "$HOST" sudo -n sh -s <<'EOF'
JROOT=/data900/sylve/jails/110
grep -q "^vram-margin = 2048" $JROOT/usr/local/etc/rustingstrata/preset.toml || \
    sed -i "s/^vram-margin = 1024/vram-margin = 2048/" $JROOT/usr/local/etc/rustingstrata/preset.toml
jexec 6 service rustingstrata restart
for i in $(seq 1 120); do
    s=$(curl -s -o /dev/null -w %{http_code} http://192.168.0.35:8080/health)
    [ "$s" = "200" ] && break
    sleep 5
done
curl -s http://192.168.0.35:8080/health
echo
EOF
fi

echo "== 3. start the test instance on :$PORT (gemma4 scheduler: --parallel 4) =="
ssh "$HOST" sudo -n jexec "$JID" sh <<EOF
export STRATA_API_KEY=$KEY
export STRATA_VK_PRIORITY=high
/tmp/rustingstrata-test serve \\
    --model /tmp/gemma-4-unified-0.8B-tiny.Q2_K.gguf \\
    --addr 0.0.0.0:$PORT --backend vulkan --gpu \\
    --parallel 4 \\
    --vram-margin 512 --ctx 8192 --threads 4 --no-webui \\
    --max-tokens 64 > /tmp/rs-smoke.log 2>&1 &
echo \$! > /tmp/rs-smoke.pid
EOF

echo "== 4. wait for health (model load) =="
ssh "$HOST" sudo -n jexec "$JID" sh -s <<EOF
for i in \$(seq 1 60); do
    s=\$(curl -s -o /dev/null -w %{http_code} http://127.0.0.1:$PORT/health)
    [ "\$s" = "200" ] && { echo READY; exit 0; }
    sleep 5
done
echo TIMEOUT
tail -20 /tmp/rs-smoke.log
exit 1
EOF

echo "== 5. one chat request =="
ssh "$HOST" sudo -n jexec "$JID" sh -s <<EOF
curl -s http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" \\
    -H "Content-Type: application/json" \\
    -d '{"messages":[{"role":"user","content":"Reply with exactly one word: pong"}],"temperature":0}'
echo
EOF

echo "== 6. four concurrent requests (parallel slots: wall time ~ one request, not four) =="
ssh "$HOST" sudo -n jexec "$JID" sh -s <<EOF
t0=\$(date +%s)
for i in 1 2 3 4; do
    curl -s http://127.0.0.1:$PORT/v1/chat/completions -H "Authorization: Bearer $KEY" \\
        -H "Content-Type: application/json" \\
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to 20 in one line (request \$i).\"}],\"temperature\":0}" -o /tmp/rs-smoke-\$i.json &
done
wait
t1=\$(date +%s)
echo "wall: \$((t1-t0)) s for 4 requests"
for i in 1 2 3 4; do echo "--- \$i"; head -c 400 /tmp/rs-smoke-\$i.json; echo; rm -f /tmp/rs-smoke-\$i.json; done
EOF

echo "== 7. teardown (the EXIT trap also covers failures of the steps above) =="
ssh "$HOST" sudo -n jexec "$JID" sh -c 'kill $(cat /tmp/rs-smoke.pid) 2>/dev/null; echo killed' || true

echo "== 8. main instance still healthy =="
ssh "$HOST" curl -s http://192.168.0.35:8080/health
echo
echo DONE
