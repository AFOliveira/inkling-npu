#!/bin/sh
# restart the bench
cd /home/afonso/inkling-npu; .venv/bin/python exp/pmu/lab.py quit 2>/dev/null; while pgrep -f "lab.py serve" >/dev/null; do sleep .2; done
nohup .venv/bin/python exp/pmu/lab.py serve > exp/pmu/out/lab.log 2>&1 &
for i in $(seq 100); do grep -q ready exp/pmu/out/lab.log && exit 0; sleep .5; done; tail -5 exp/pmu/out/lab.log; exit 1
