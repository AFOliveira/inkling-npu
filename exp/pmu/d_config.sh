#!/bin/sh
# client settings for longer contexts: sh exp/pmu/d_config.sh [tokens]   (default 131072, what `inkling serve` offers). Keeps the first old files as *.before-ctx
n=${1:-131072}; p=~/.pi/agent/models.json; o=~/.config/opencode/opencode.jsonc
set_() { [ -f "$1" ] || return; [ -f "$1.before-ctx" ] || cp "$1" "$1.before-ctx"; sed -i "/inkling-2-mini/,\$ s/\"$2\": [0-9]\+/\"$2\": $n/" "$1"; echo "$1: $(grep -o "\"$2\": [0-9]*" "$1" | tr '\n' ' ')"; }
set_ $p contextWindow; set_ $o context
