#!/bin/bash
# the same as checks.sh for another copy of the project (first argument: its folder)
O=$1; shift; cd /home/afonso/inkling-npu; exec 9> exp/pmu/out/gpu.lock; flock -w 1500 9 || { echo "no turn within 25 minutes"; exit 1; }
timeout 10 .venv/bin/python exp/pmu/lab.py quit 2>/dev/null; for i in $(seq 50); do pgrep -f "[l]ab.py serve" > /dev/null || break; sleep .2; done; for p in $(pgrep -f "[l]ab.py serve"); do kill -9 $p; done
cd $O || exit 1; for c in "$@"; do s=$(date +%s); timeout 900 .venv/bin/python $c 2>&1 9>&- | tail -${LINES_:-8} | cut -c1-400; echo "== $c (in $O): ${PIPESTATUS[0]} after $(($(date +%s) - s)) s"; done
