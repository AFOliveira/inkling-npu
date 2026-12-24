#!/bin/bash
# mkc.sh NAME NU ND HR: a version with core.py
cd /home/afonso/inkling-npu; echo "NU=$2; ND=$3; HR=$4; exec(open('exp/pmu/core.py').read())" | python3 exp/pmu/mk.py $1 || exit 1; exp/pmu/size.sh $1 2>/dev/null | grep -E "^(up|down|up1|down1) " | tr '\n' ';'; F=$(grep -l "^\.kernel up1$\|^//\.kernel up1$" exp/pmu/out/asm_$1/*_entry_*.asm | head -1); python3 exp/pmu/loops.py $F | cut -c1-150 | head -1
