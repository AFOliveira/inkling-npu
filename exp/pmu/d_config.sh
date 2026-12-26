#!/bin/sh
# client settings for longer contexts: sh exp/pmu/d_config.sh [tokens]   (default 131072). Keeps the old files as *.before-ctx. Not run yet
n=${1:-131072}; p=~/.pi/agent/models.json; o=~/.config/opencode/opencode.jsonc
grep -q '"contextWindow": 32768' $p && cp $p $p.before-ctx && sed -i "s/\"contextWindow\": 32768/\"contextWindow\": $n/" $p && echo "$p: $n"
grep -q '"context": 32768' $o && cp $o $o.before-ctx && sed -i "s/\"context\": 32768/\"context\": $n/" $o && echo "$o: $n"
