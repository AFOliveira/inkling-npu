#!/bin/bash
# gives the bench's memory back: ends it under the lock (q.sh starts it again)
cd /home/afonso/inkling-npu; exec 9> exp/pmu/out/gpu.lock; flock -w 540 9 && { .venv/bin/python exp/pmu/lab.py quit; sleep 2; } 2>&1 | tail -1
