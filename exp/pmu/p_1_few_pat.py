# reads of 8 and of 24 random experts by different patterns: speed in the long run, what start and end cost, accesses per activation of a DRAM row. args: layers,.. kernel:threads[:b] ..   (b: large register file)
import sys, ctypes; sys.path.insert(0, "exp/pmu"); import p_1_few_mc; L = base.L; src = open("exp/pmu/p_1_few_pat.cl").read(); h = hashlib.sha1(src.encode()).hexdigest()[:8]; pr = {}; ok = lambda r: r if r >= 0 else (_ for _ in ()).throw(RuntimeError(L.g_msg().decode()[:1500]))
keep_ = L.g_use(0); mc = p_1_few_mc.MC(); LY = list(map(int, args[0].split(","))); rng = np.random.default_rng(5); al = lambda n, h: L.g_alloc(n, h); Y = al(4096, 0); n0 = L.g_count(); tmp = []
def prog(b):
    if b not in pr: pr[b] = ok(L.g_program(src.encode(), b"-cl-std=CL3.0 -cl-mad-enable" + (b" -cl-intel-256-GRF-per-thread" if b else b""), f"{D}/out/p1few_{h}{'b' if b else ''}.bin".encode()))
    L.g_use(pr[b])
PS = {}
for l in LY:
    for n in (8, 24):
        p = al(4096, 0); a = np.zeros(256, np.int32); a[1] = n; a[8:8 + n] = rng.choice(128, n, replace=False); L.g_copy(p, a.ctypes.data, a.nbytes); PS[l, n] = p; tmp.append(p)
V = {l: L.g_view(base.EW[l], 128 * 3981312, 1) for l in LY}
def add(n, v, p, th): a = np.array([v, Y, p], np.uint64); return ok(L.g_add(n.encode(), b"mpp", a.ctypes.data, th * 16, 1, 16, 1, 0, 1, 256))
R = []
for a in args[1:]:
    n, th, *b = a.split(":"); c = {}
    for k in (8, 24):
        c[k] = []
        for l in LY: prog(bool(b)); add("reset", V[l], PS[l, k], 1); c[k].append(add(n, V[l], PS[l, k], int(th)))
    R.append((a, c, {8: [], 24: []}, []))
idle = mc.read(); time.sleep(.3); idle = mc.rate(idle, mc.read()); order = np.random.default_rng()
for r in range(9):
    for i in order.permutation(len(R)):
        a, c, t, m = R[i]
        for k in (8, 24):
            x = mc.read(); L.g_run(c[k][0] - 1, c[k][-1] + 1, 1, 1); x = mc.rate(x, mc.read()); sp = L.g_spans()
            if r: t[k].append([sp[2 * q + 1] - sp[2 * q] for q in c[k]]); k == 24 and m.append((x["cas_rd"] / x["act_rd"], x["miss"] / x["act"], x["cas_rd"] * 64 / 1e9))
print(f"layers {LY}; idle machine {idle['cas_rd'] * 64 / 1e9:.1f} GB/s read, {idle['cas_wr'] * 64 / 1e9:.1f} written; {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz {temp()}C")
for a, c, t, m in R:
    u, v = np.median(np.array(t[8], float), 0), np.median(np.array(t[24], float), 0); run = 16 * 3981312 / (v - u); edge = u - 8 * 3981312 / run; m = np.median(np.array(m), 0)
    print(f"{a:14s} 8 experts {np.mean(u)/1e3:6.1f} us = {8*3981312/np.mean(u):5.1f} GB/s; in the long run {np.mean(run):5.1f} GB/s, start and end cost {np.mean(edge)/1e3:5.1f} us;  {m[0]:.2f} reads per activation, {m[1]*100:.0f}% of them after a page miss" + ("   per layer " + " ".join(f"{q:.1f}" for q in run) if len(LY) > 1 else ""), flush=True)
L.g_drop(n0, L.g_count()); [L.g_free(p) for p in tmp + [Y]]; mc.close(); L.g_use(base.main)
