#!/bin/bash
# runs the project's checks one after the other with an engine of their own: waits for the GPU's queue (exp/pmu/q.sh), stops the bench, which the next q.sh starts again.  checks.sh "src/check_exact.py" "src/check_rewind.py 6500" ...
cd /home/afonso/inkling-npu; exec 9> exp/pmu/out/gpu.lock; flock -w 1500 9 || { echo "no turn within 25 minutes"; exit 1; }
timeout 10 .venv/bin/python exp/pmu/lab.py quit 2>/dev/null; for i in $(seq 50); do pgrep -f "[l]ab.py serve" > /dev/null || break; sleep .2; done; for p in $(pgrep -f "[l]ab.py serve"); do kill -9 $p; done; bad=0
for c in "$@"; do n=$(echo "$c" | tr -c 'A-Za-z0-9\n' _ | cut -c1-60); s=$(date +%s); timeout 900 .venv/bin/python $c > exp/pmu/out/check_$n.txt 2>&1 9>&-; r=$?; [ $r = 0 ] || bad=1; echo "== $c: exit $r after $(($(date +%s) - s)) s"; tail -${LINES_:-6} exp/pmu/out/check_$n.txt | cut -c1-400; done; exit $bad
