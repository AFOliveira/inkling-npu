#!/bin/bash
# runs the versions given one after the other (GPU timings must not overlap); results go to log.jsonl and to stdout
cd /home/afonso/inkling-npu; for v in "$@"; do IFS=: read a b <<< "$v"; .venv/bin/python exp/pmu/lab.py $a $b 2>&1 | tail -4; done
echo "paranoid $(cat /proc/sys/dev/i915/perf_stream_paranoid) $(cat /proc/sys/kernel/perf_event_paranoid) $(date +%H:%M)"
