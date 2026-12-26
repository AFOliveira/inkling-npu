#!/bin/sh
# d_best.patch (code) from exp/pmu/v/D_grow against src/
cd /home/afonso/inkling-npu; for f in gpu.c gpu.py runtime.py serve.py chat.py; do diff -u --label a/src/$f --label b/src/$f src/$f exp/pmu/v/D_grow/$f; done > exp/pmu/d_best.patch; git apply --check exp/pmu/d_best.patch && echo "d_best.patch applies: $(git apply --numstat exp/pmu/d_best.patch | awk '{a+=$1; b+=$2} END {print "+" a " -" b}')"
