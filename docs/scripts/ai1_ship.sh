#!/bin/sh
# Ship the release binary (+ g4bench.c) to the ai1 jail: /tmp/g4p.
# Run from the opencode jail, repo root or anywhere.
# Usage: sh docs/scripts/ai1_ship.sh [path-to-binary]
#   (default: target/release/rustingstrata)
# The JID is resolved by jail name every run (JIDs are boot-volatile).
set -eu
HOST=${STRATA_HOST:-denis@192.168.0.10}
JAIL=${STRATA_JAIL:-ai1}
BIN=${1:-target/release/rustingstrata}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$BIN" ] || { echo "no binary: $BIN" >&2; exit 2; }
JID=$(ssh "$HOST" jls | awk -v w="$JAIL" 'NR>1 && $(NF-1)==w {print $1}')
[ -n "$JID" ] || { echo "jail '$JAIL' not found on $HOST" >&2; exit 1; }
echo "jail $JAIL = JID $JID; shipping $BIN"
ssh "$HOST" "sudo -n jexec $JID sh -c 'mkdir -p /tmp/g4p'"
ssh "$HOST" "sudo -n jexec $JID sh -c 'cat > /tmp/g4p/rustingstrata.e && chmod +x /tmp/g4p/rustingstrata.e && ls -la /tmp/g4p/rustingstrata.e'" < "$BIN"
ssh "$HOST" "sudo -n jexec $JID sh -c 'cat > /tmp/g4bench.c'" < "$HERE/g4bench.c"
echo "shipped: ai1:/tmp/g4p/rustingstrata.e + ai1:/tmp/g4bench.c"