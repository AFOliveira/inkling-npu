# long reading in the real engine: speed per stretch, GPU clock, throttle reasons, temperature. args: tokens
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time, threading, glob; sys.path[:0] = ["src", "exp"]; import numpy as np; from gpu import open_engine; from tokenizers import Tokenizer
N = int(sys.argv[1]); tk = Tokenizer.from_file("models/src/tokenizer.json"); q = tk.encode(open("/usr/lib/python3.12/argparse.py").read() + open("cache/long.txt").read() + open("/usr/lib/python3.12/tarfile.py").read()).ids[:N]; e = open_engine("models/i4cw", max(4096, N + 64), verbose=False); e.warm(); G = "/sys/class/drm/card1/gt/gt0/"; rd = lambda f: open(f).read().strip(); C, Tm, why, run = [], [], {}, [1]
tz = [t for t in glob.glob("/sys/class/thermal/thermal_zone*") if rd(t + "/type") == "x86_pkg_temp"][0]
def look():
    while run:
        C.append(int(rd(G + "rps_act_freq_mhz"))); Tm.append(int(rd(tz + "/temp")) / 1000)
        for f in glob.glob(G + "throttle_reason_*"): why[os.path.basename(f)[16:]] = why.get(os.path.basename(f)[16:], 0) + int(rd(f))
        time.sleep(.05)
th = threading.Thread(target=look); th.start(); t0 = time.perf_counter(); last = t0
for i in range(0, N, 256):
    e.forward(q[i:i + 256], False)
    if (i // 256) % 8 == 7: t = time.perf_counter(); print(f"  to {i+256}: {2048/(t-last):.0f} tok/s, {np.mean(C[-30:]):.0f} MHz, {Tm[-1]:.0f} C", flush=True); last = t
dt = time.perf_counter() - t0; run.clear(); th.join(); print(f"{N} tokens in {dt:.1f} s: {N/dt:.0f} tok/s; throttled in {({k: f'{v/len(C)*100:.0f}%' for k, v in why.items() if v})} of {len(C)} looks")
