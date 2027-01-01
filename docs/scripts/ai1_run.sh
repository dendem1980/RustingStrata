#!/bin/sh
# Run a script inside the ai1 jail (prod + GPU). Run from the opencode jail.
# Usage: sh ai1_run.sh <script.sh> [KEY=VALUE ...]
#   KEY=VALUE pairs are exported inside the jail before the script runs.
#   Values must not contain spaces (use commas, e.g. RUNS=1:mtp,2:nomtp).
# The JID is resolved by jail name every run (JIDs are boot-volatile).
set -eu
HOST=${STRATA_HOST:-denis@192.168.0.10}
JAIL=${STRATA_JAIL:-ai1}
SCRIPT=$1; shift
[ -f "$SCRIPT" ] || { echo "no such script: $SCRIPT" >&2; exit 2; }
JID=$(ssh "$HOST" jls | awk -v w="$JAIL" 'NR>1 && $(NF-1)==w {print $1}')
[ -n "$JID" ] || { echo "jail '$JAIL' not found on $HOST" >&2; exit 1; }
ENVCMD=""
for kv in "$@"; do
  case "$kv" in
    *=*) case "$kv" in *" "*) echo "env value with space: $kv" >&2; exit 2 ;; esac
         ENVCMD="$ENVCMD $kv" ;;
    *) echo "not a KEY=VALUE pair: $kv" >&2; exit 2 ;;
  esac
done
echo "jail $JAIL = JID $JID; running $SCRIPT${ENVCMD:+ with$ENVCMD}"
ssh "$HOST" "sudo -n jexec $JID env$ENVCMD sh -s" < "$SCRIPT"