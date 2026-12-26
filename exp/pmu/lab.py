"""Test bench: keeps the weights loaded and compares versions of the kernels in turn, in one process, so that clocks and temperature hit both alike.
python exp/pmu/lab.py serve            in the background; then per test
python exp/pmu/lab.py NAME [BASE]      compares folder exp/pmu/v/NAME (gpu.cl, gpu.py; what is missing comes from src/) with BASE (default: src/)"""
import os, sys, json, time, socket; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.update(NEOReadDebugKeys="1", ReturnRawGpuTimestamps="1"); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); D = ROOT + "/exp/pmu"; SOCK = D + "/out/lab.sock"; LOG = D + "/log.jsonl"
if __name__ == "__main__" and sys.argv[1] != "serve":
    c = socket.socket(socket.AF_UNIX); c.connect(SOCK); c.sendall((json.dumps(sys.argv[1:]) + "\n").encode()); f = c.makefile(); [print(l, end="", flush=True) for l in f]; sys.exit()
sys.path.insert(0, ROOT + "/src"); os.chdir(ROOT); import copy, glob, hashlib, importlib.util, traceback, numpy as np, gpu
def rd(f):
    try: return open(f).read().strip()
    except OSError: return ""
def temp(): return max([int(rd(f)) for f in glob.glob("/sys/class/thermal/thermal_zone*/temp") if rd(f).isdigit()] or [0]) // 1000
lib = gpu.library
class Shared:
    """the library with one uncached view per block of weights, shared by all versions: with new ones for every version, the 6th ran at half speed"""
    def __init__(s, L): s.__dict__.update(L=L, v={})
    def __getattr__(s, k): return getattr(s.L, k)
    def g_spans(s):
        """start and end of every kernel in ns of the GPU's own clock. The driver's usual times are shifted by a different 0.1-0.3 ms for every batch, too much to compare them with the counters"""
        return (np.ctypeslib.as_array(s.L.g_spans(), (2 * s.L.g_count(),)).astype(np.float64) * (1e3 / 19.2)).astype(np.int64)
    def g_times(s, b, n): raise RuntimeError("times() counts in clock ticks here: use g_spans()")
    def g_view(s, p, n, how):
        k = getattr(p, "value", p), n, how
        if k not in s.v: s.v[k] = s.L.g_view(p, n, how)
        return s.v[k]
one = Shared(lib()); gpu.library = lambda: one
base = gpu.GpuEngine("models/i4cw", 12288, draft=False); z = np.load("cache/trace.npz"); ids, ref = z["ids"].tolist(), z["logits"]; pc = time.perf_counter; made = {}
def load(name):
    """an engine that shares the weights of `base` but has its own kernels, commands and small buffers"""
    d = ROOT + "/src" if name == "src" else f"{D}/v/{name}"; pick = lambda f: d + "/" + f if os.path.exists(d + "/" + f) else ROOT + "/src/" + f
    if not os.path.isdir(d): raise SystemError(f"no folder {d}")
    src, py = open(pick("gpu.cl")).read(), pick("gpu.py"); key = hashlib.sha1((src + open(py).read() + rd(d + "/opts")).encode()).hexdigest()[:12]
    if key in made: made[key] = made.pop(key); return made[key]                # the one just used is thrown out last
    while len(made) >= 3: old = made.pop(next(k for k in made)); base.L.g_drop(*old.cmds); [base.L.g_free(p) for p in old.mine]
    sp = importlib.util.spec_from_file_location("gpu_" + key, py); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); e = copy.copy(base); e.__class__ = m.GpuEngine; e.mine = []; al = base.L.g_alloc
    o = f"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT={m.MT} -DRR={m.RR} -DFLOOR=8192 -DNVR=200060 {rd(d + '/opts')}"; e.src, e.o, e.blob = src, o, f"{D}/out/k_{key}"; t = pc(); e.main = e.ok(e.L.g_program(src.encode(), o.encode(), f"{D}/out/k_{key}.bin".encode())); buf = m.GpuEngine.buf
    def track(shape, t=np.float32, host=True): r = buf(e, shape, t, host); e.mine.append(r.ctypes.data if host else r); return r
    e.buf = track
    if hasattr(m.GpuEngine, "prepare"): e.prepare()
    n0 = e.L.g_count(); e.build(); getattr(e, "finals", lambda: 0)(); e.reset(); e.key = key; e.cmds = (n0, e.L.g_count()); made[key] = e; return e
def fill(e, n=60): e.reset(); e.prefill(ids[:n]); e.check(ids[n:n + 8]); e.check(ids[n:n + 1])
ls = lambda x: (lambda y: y - np.logaddexp.reduce(y))(np.tanh(x.astype(np.float64) / 30) * 30)
def compare(a, b, say, reps={1: 60, 4: 20, 8: 14, 64: 3}):
    """time of b relative to a, for batches of n tokens; and whether the logits are the same"""
    r = {}; [fill(e) for e in (a, b)]; ya, yb = [[*(e.check(ids[60:60 + n])[j].copy() for n in (1, 4, 8) for j in range(n)), e.forward(ids[60:124], raw=True).copy()] for e in (a, b)]; assert np.isfinite(ya).all(), 'the version compared with gives NaN: bench is broken'; assert np.isfinite(yb).all(), 'NaN logits'; d = max(np.abs(p.astype(np.float32) - q).max() for p, q in zip(ya, yb)); [fill(e) for e in (a, b)]
    kl = float(np.mean([(np.exp(ls(p)) * (ls(p) - ls(q))).sum() for p, q in zip(ya, yb)])) if d else 0.; f0 = rd("/sys/class/drm/card1/gt_act_freq_mhz")
    for n, k in reps.items():
        T = [[], []]
        for i in range(k):
            for j in ((0, 1) if i % 2 else (1, 0)): e = (a, b)[j]; t = pc(); e.check(ids[60:60 + n]) if n < 9 else e.run(ids[60:60 + n]); T[j].append((pc() - t) * 1e3)
        x, y = map(np.array, T); q = y / x; r[n] = [round(float(np.median(x)), 2), round(float(np.median(y)), 2), round(float(np.median(q) - 1) * 100, 1), round(float(1.25 * np.std(q) / k ** .5) * 100, 1)]
    return dict(ms={str(n): v for n, v in r.items()}, same=bool(d == 0), diff=float(d), kl=kl, mhz=f0, temp=temp())
def main():
    if os.path.exists(SOCK): os.remove(SOCK)
    s = socket.socket(socket.AF_UNIX); s.bind(SOCK); s.listen(4); print("ready", flush=True)
    while True:
        c, _ = s.accept(); f = c.makefile("rw")
        def say(*x, **k):
            try: f.write(" ".join(map(str, x)) + "\n"); f.flush()
            except (OSError, ValueError): pass
        try:
            a = json.loads(f.readline()); name, bn = a[0], a[1] if len(a) > 1 else "src"
            if name == "run": exec(compile(open(a[1]).read(), a[1], "exec"), dict(globals(), print=say, args=a[2:])); f.close(); c.close(); continue
            if name == "quit": f.close(); c.close(); os._exit(0)
            A, B = load(bn), load(name)
            assert A is not B, 'same files give the same engine: change a comment to get a control'
            r = compare(A, B, say); assert r['ms']['1'][0] < 65, f"bench is in its slow state (T=1 {r['ms']['1'][0]} ms): restart it"; N = sum(1 for _ in open(LOG)) + 1 if os.path.exists(LOG) else 1; r = dict(test=N, at=time.strftime("%m-%d %H:%M:%S"), name=name, base=bn, key=B.key, **r); open(LOG, "a").write(json.dumps(r) + "\n")
            say(f"#{N} {name} against {bn}: " + "  ".join(f"T={n} {v[0]:.1f}->{v[1]:.1f} ms ({v[2]:+.1f}% ±{v[3]})" for n, v in r["ms"].items()) + f"  logits {'identical' if r['same'] else 'differ by %.3f, KL %.5f' % (r['diff'], r['kl'])}  {r['mhz']} MHz {r['temp']}C")
        except Exception: say(traceback.format_exc()[-1800:])
        try: f.close(); c.close()
        except OSError: pass
if __name__ == "__main__": main()
