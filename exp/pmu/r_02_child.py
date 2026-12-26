"""r1's own fit(), move() and most() with the real driver: the caches of 8 visits in GPU-only memory, nothing else. What is left to other programs when they grow while memory is short?
args: folder (src/, driver/) wait. Memory: only the difference to the real MemAvailable is made up, so that `left` bytes are available at the start of a step"""
import os, sys, time, glob; D, WAIT = sys.argv[1], float(sys.argv[2]); sys.path.insert(0, D + "/src"); import numpy as np, gpu; from runtime import NoRoom
real = gpu.available; GB = 1e9; assert real() > 4.6 * GB, f"only {real() / GB:.1f} GB left: not started"
class E(gpu.GpuEngine):
    def __init__(s, ctx):
        s.L = gpu.library(); assert s.L.g_init(b"kernel void t(global int *x) { x[get_global_id(0)] = 1; }", b"-cl-std=CL3.0", D.encode() + b"/t.bin") == 0, s.L.g_msg()
        s.PF, s.n, s.hi, s.base, s.marks, s.draft = ctx - 1, 0, 0, 0, {}, None; s.cap = gpu.START; s.kv = [(s.cache(s.cap), s.cache(s.cap), s.cap, True) for _ in range(8)]; s.uses = {(v, k): [] for v in range(8) for k in ("K", "V", "cap")}
def books():
    """GB of GPU memory this process holds, by the kernel's own books, beyond what the caches need"""
    for f in glob.glob("/proc/self/fdinfo/*"):
        try: d = dict(l.split(":", 1) for l in open(f).read().splitlines() if ":" in l)
        except OSError: continue
        if int(d.get("drm-resident-system0", "0").split()[0]) > 1000: return int(d["drm-resident-system0"].split()[0]) * 1024 / GB - sum(x[2] for x in s.kv) * gpu.KVB / GB
    return float("nan")
def short(left): off = real() - int(left * GB); gpu.available = lambda: real() - off
def plenty(): gpu.available = real
def step(e, n, left, look=(0, 1, 2, 5, 9, 10.5, 12)):
    """grow to n tokens with `left` GB available before; what is left afterwards"""
    e.n = e.cap; short(left); c = e.cap; a = gpu.available(); t = time.time()
    try: e.fit(n); what = f"{c} -> {e.cap} tokens in {time.time() - t:.2f} s (the caches are {8 * (e.cap - c) * gpu.KVB / GB:.2f} GB larger)"
    except NoRoom as x: what = f"NoRoom: {x}"
    t = time.time(); out = []
    for w in look:
        if WAIT < 5 and w > 2: break
        while time.time() - t < w: time.sleep(.01)
        out.append(f"{w} s {gpu.available() / GB:.2f} (kept {books():.2f}, most {e.most()})")
    print(f"  {a / GB:.2f} GB left, {what}. Left after " + ", ".join(out), flush=True)
s = E(262144); print(f"{os.path.basename(D)}, NEOReadDebugKeys {os.environ.get('NEOReadDebugKeys')}, reuse {os.environ.get('ExperimentalEnableDeviceAllocationCache', 'default')}; promised to others {gpu.RESERVE / GB:.2f} GB; really available {real() / GB:.1f} GB")
peak = lambda n: 8 * gpu.KVB * 2.3 * n / GB; spare = real() / GB - 3.3; cases = [(n, left) for n, left in ((34000, 3.6), (60000, 3.8), (100000, 4.0)) if peak(n) < spare]; cases = cases[:1] + cases[1:][-1:]
for k, (n, left) in enumerate(cases):
    plenty(); s.n = 0; s.fit(n); time.sleep(WAIT); step(s, s.cap + 1, left)
    if k == 0:                                                               # so little left that fit() goes on in steps of 1,024 tokens
        plenty(); time.sleep(.5); need = (s.cap * gpu.KVB + 8 * 1024 * gpu.KVB) / GB; print("  steps of 1,024 tokens:"); step(s, s.cap + 1, gpu.RESERVE / GB + need + .08, (0, 4)); c = s.n = s.cap
        try: s.fit(c + 1); print(f"  the next step, 4 s later: {c} -> {s.cap}, {gpu.available() / GB:.2f} GB left")
        except NoRoom as x: print(f"  the next step, 4 s later, {gpu.available() / GB:.2f} GB left: NoRoom: {x}")
        plenty(); time.sleep(WAIT)
os._exit(0)
