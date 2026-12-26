#!/bin/bash
# the only way to the GPU while several people work: one test at a time, bench started again if it died.  q.sh NAME [BASE] | q.sh run SCRIPT ARGS..   (at most 170 s per turn)
# on battery below 35% it waits up to 8 minutes for the charger
cd /home/afonso/inkling-npu; power() { [ "$(cat /sys/class/power_supply/BAT0/status)" != Discharging ] || [ "$(cat /sys/class/power_supply/BAT0/capacity)" -ge 35 ]; }
for i in $(seq 48); do power && break; sleep 10; done; exec 9> exp/pmu/out/gpu.lock; flock -w 540 9 || { echo "waited 9 minutes for the GPU, try again"; exit 1; }
power || { echo "ON BATTERY with $(cat /sys/class/power_supply/BAT0/capacity)% left: no GPU tests until the laptop is plugged in. Try again"; exit 1; }
alive() { .venv/bin/python - <<'P' 2>/dev/null
import socket; c = socket.socket(socket.AF_UNIX); c.settimeout(5); c.connect("exp/pmu/out/lab.sock"); c.sendall(b'["run", "exp/pmu/ping.py"]\n'); assert b"pong" in c.recv(100)
P
}
if ! alive; then echo "(bench was down: starting it again)"; for p in $(pgrep -f "[l]ab.py serve"); do kill -9 $p; done; sleep 1; sh exp/pmu/lab.sh 9>&- || exit 1; fi
a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); [ $a -ge 4 ] || { echo "only $a GB of memory left: not started"; exit 1; }
timeout 170 .venv/bin/python exp/pmu/lab.py "$@" 9>&-; r=$?; [ $r = 124 ] && { echo "over 170 s: stopped, bench will be restarted"; for p in $(pgrep -f "[l]ab.py serve"); do kill -9 $p; done; }; exit $r
