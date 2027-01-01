#!/bin/sh
# Prod health on ai1. Run inside the jail (via docs/scripts/ai1_run.sh).
# Safe any time: does not stop or restart anything.
service rustingstrata status 2>/dev/null || echo "service rustingstrata not found (not the ai1 jail?)"
curl -s --max-time 5 http://127.0.0.1:8080/health | head -c 300 || echo "(health endpoint unreachable)"
echo
if [ -f /tmp/g4p_done ]; then
  ls -la /tmp/g4p_done
fi