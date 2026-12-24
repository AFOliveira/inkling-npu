#!/bin/bash
# size.sh VERSION [big]: code size of every kernel of a version, KB; big: of the program for large batches
cd /home/afonso/inkling-npu; f=exp/pmu/v/$1/gpu.cl; [ -f $f ] || f=src/gpu.cl; o=$(cat exp/pmu/v/$1/opts 2>/dev/null); d=exp/pmu/out/asm_$1; rm -rf $d; mkdir -p $d
export LD_LIBRARY_PATH=$(find $PWD/driver/root -name "libigdgmm.so.12" -printf '%h:')$(find $PWD/driver/root -name "libigc.so.2" -printf '%h:') OCL_ICD_VENDORS=$PWD/driver/icd
NEO_CACHE_PERSISTENT=0 IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=$PWD/$d exp/pmu/out/spill $f "-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros $([ "$2" = big ] && echo "-DBIG -cl-intel-256-GRF-per-thread") -DMT=256 -DRR=512 -DFLOOR=8192 -DNVR=200060 $o" | grep -v "spill      0"
t=0; for f in $d/*_entry_*.asm; do k=$(grep -m1 -oE "//\.kernel \S+|^\.kernel \S+" $f | awk '{print $2}'); c=$(grep -c "{Compacted\|Compacted," $f); n=$(grep -cE "^(\([^)]*\))?\s+(\([^)]*\)\s+)?[a-z]" $f); b=$((n*16-c*8)); echo -n "$k $((b/1024)).$((b%1024*10/1024)); "; t=$((t+b)); done; echo "total $((t/1024)) KB"
