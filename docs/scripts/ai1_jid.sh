#!/bin/sh
# JID by jail name. Run from the opencode jail.
# Usage: sh ai1_jid.sh [jail-name]     (default: ai1)
#
# jls on free1 does NOT support name=/jid= filters ("unknown parameter").
# The name is the second-to-last jls column (the path is last), so an empty
# IP column does not shift it. JIDs are assigned at boot in start order and
# may change after a reboot -- never hardcode them, resolve by name.
set -eu
HOST=${STRATA_HOST:-denis@192.168.0.10}
NAME=${1:-ai1}
ssh "$HOST" jls | awk -v w="$NAME" 'NR>1 && $(NF-1)==w {print $1}'