#!/usr/bin/env bash
# clock.sh reset | clock.sh   -> prints elapsed and remaining minutes of a 120-minute run
cd "$(dirname "$0")/.." && mkdir -p .autorun
if [ "${1:-}" = reset ] || [ ! -f .autorun/start ]; then date +%s > .autorun/start; fi
e=$(( ($(date +%s) - $(cat .autorun/start)) / 60 ))
echo "AUTORUN CLOCK: elapsed=${e} min remaining=$((120 - e)) min"
