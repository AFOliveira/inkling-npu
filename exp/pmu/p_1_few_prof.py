"""How a counter runs inside a kernel: its mean rate against the time since the kernel's start and before its end, from the files of m54_counters.py or p_1_few_oa.py.
nice -n 19 taskset -c 20,21 .venv/bin/python -W ignore exp/pmu/p_1_few_prof.py FILE KERNEL [set:counter[,counter..] ..]   (counters by the start of their name, several are added up; default: bytes read from memory)
The two clocks drift apart by up to 0.1 ms within a step, in jumps, so the kernels are moved onto the counters' clock window by window (a common straight line, as in why.py, mixes neighbouring kernels)"""
import os, sys, pickle; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, why
U = 1000.; G = np.arange(-100, 564, 4)                                         # resolution of the coverage in ns, shifts tried in us
class Cover:
    """how long every state lasted inside the intervals s..e, for any shift that is a multiple of U"""
    def __init__(c, P, s, e, ix):
        c.a0, b0 = P[0][0], P[-1][1]; n = int((b0 - c.a0) / U) + 2; g = c.a0 + np.arange(n) * U; c.C = np.zeros((n, len(ix)), np.float32); by = {}
        for a, b, m in P: by.setdefault(ix[m], []).append((a, b))
        for i, l in by.items(): l = np.array(l); k = l.ravel(); v = np.cumsum((l[:, 1] - l[:, 0])); y = np.stack([v - (l[:, 1] - l[:, 0]), v], 1).ravel(); c.C[:, i] = np.interp(g, k, y)
        c.n = n; c.s, c.e = ((x - c.a0) / U for x in (s, e))
    def at(c, x): i = np.clip(np.floor(x).astype(int), 0, c.n - 2); f = np.clip(x - i, 0, 1)[:, None].astype(np.float32); return c.C[i] * (1 - f) + c.C[i + 1] * f
    def __call__(c, us): return c.at(c.e - us) - c.at(c.s - us)
def align(x, least=.4, W=1.7e6, step=1e6):
    """per step: start and end of the intervals, their values, the kernels on the counters' clock with the quality of the fit there"""
    t, d, v = x["t"], x["d"], x["v"].astype(np.float64); ok = (x["why"] == 1) & (d > 13000) & (d < 14000); t, d, v = t[ok], d[ok], v[ok]; K = [why.states([(a, b, why.short(n)) for a, b, n in y]) for y in x["K"]]; ix = {n: i for i, n in enumerate(sorted({p[2] for y in K for p in y}))}; T = []
    sig = [i for i, k in enumerate(x["k"]) if k[0].startswith("raw") or "Gti" in k[0]] or list(range(v.shape[1])); sd = v[:, sig].std(0); sig = [i for i, q, m in zip(sig, sd, v[:, sig].mean(0)) if q > .05 * abs(m)]; sd = v[:, sig].std(0)
    for u, (P, raw) in enumerate(zip(K, x["K"])):
        a0, b0 = P[0][0], P[-1][1]; m = (t > a0 - 1e6) & (t - d < b0 + 1e6)
        if m.sum() > 50: s, e = (t - d)[m], t[m]; T.append((P, raw, a0, b0, s, e, v[m], (v[m][:, sig] / sd).astype(np.float32), Cover(P, s, e, ix), x["ver"][u] if "ver" in x else 0))
    solve = lambda B, C: np.linalg.solve(B.T @ B + 1e6 * np.eye(B.shape[1]), B.T @ C)
    def common(q):
        P, raw, a0, b0, s, e, z, Y, cov, _ = q; best = -9, 0, 0; w = np.clip((s - a0) / (b0 - a0), 0, 1)
        for g in range(-100, 540, 20):
            for k in (0, 50, 100):
                A = cov(g + k * w); u = A.sum(1) > 0; B, C = A[u].astype(float), Y[u].astype(float); r = 1 - ((C - B @ solve(B, C)) ** 2).sum() / ((C - C.mean(0)) ** 2).sum(); best = max(best, (r, g, k))
        return best, best[1] + best[2] * w
    F = [common(q) for q in T]; g0 = max(f[0][0] for f in F); use = [i for i, f in enumerate(F) if f[0][0] > g0 - .1]; sh = [f[1] for f in F]; paths = []
    for it in range(3):
        BB = CC = 0
        for i in use: A = T[i][8](sh[i]).astype(float); u = A.sum(1) > 0; BB = BB + A[u].T @ A[u]; CC = CC + A[u].T @ T[i][7][u]
        M = np.linalg.solve(BB + 1e6 * np.eye(len(ix)), CC).astype(np.float32); paths = []
        for P, raw, a0, b0, s, e, z, Y, cov, _ in T:
            cs = np.arange(a0, b0 + step, step); lo, hi = np.searchsorted(s, cs - W), np.searchsorted(e, cs + W); ok = hi > lo + 5; cs, lo, hi = cs[ok], lo[ok], hi[ok]
            Q = np.concatenate([[0], np.cumsum((Y.astype(float) ** 2).sum(1))]); Z = np.concatenate([np.zeros((1, Y.shape[1])), np.cumsum(Y.astype(float), 0)]); var = Q[hi] - Q[lo] - ((Z[hi] - Z[lo]) ** 2).sum(1) / (hi - lo) + 1e-9
            R = np.empty((len(cs), len(G)))
            for j, g in enumerate(G): E = np.concatenate([[0], np.cumsum(((Y - cov(g) @ M) ** 2).sum(1), dtype=float)]); R[:, j] = 1 - (E[hi] - E[lo]) / var
            best = R[0].copy(); back = []; far = np.abs(G[:, None] - G[None]) / 8 * .05                 # a smooth path through the windows
            for r in R[1:]: h = best[None] - far; b = h.argmax(1); back.append(b); best = h[np.arange(len(G)), b] + r
            p = [int(best.argmax())]
            for b in back[::-1]: p.append(int(b[p[-1]]))
            p = np.array(p[::-1]); paths.append((cs, G[p], R[np.arange(len(cs)), p]))
        sh = [np.interp(q[4], c, g) for q, (c, g, r) in zip(T, paths)]; use = [i for i, p in enumerate(paths) if np.median(p[2]) > least] or use
    out = []
    for q, (c, g, r) in zip(T, paths): P, raw, a0, b0, s, e, z, Y, cov, ver = q; f = lambda y: y + 1e3 * float(np.interp(y, c, g)); out.append((s, e, z, [(f(a), f(b), n, float(np.interp((a + b) / 2, c, r))) for a, b, n in raw], ver))
    return out
def rows(S, kernel, col, edges, end=False, least=.4, pick=None, ver=0):
    A, Y, W = [], [], []
    for u, (s, e, z, K, vr) in enumerate(S):
        no = -1
        if vr != ver: continue
        for a, b, n, q in K:
            if n != kernel and not (kernel.endswith("*") and n.startswith(kernel[:-1])): continue
            no += 1
            if q < least or (pick and not pick(no, a, b)): continue
            for k in range(np.searchsorted(s, a - 60000), min(np.searchsorted(e, b + 60000) + 1, len(s))):
                lo, hi = (s[k] - a, e[k] - a) if not end else (b - e[k], b - s[k])
                if lo < edges[0] * 1e3 or hi > edges[-1] * 1e3 or (not end and e[k] > b) or (end and s[k] < a): continue
                A.append([max(0, min(hi, edges[i + 1] * 1e3) - max(lo, edges[i] * 1e3)) for i in range(len(edges) - 1)]); Y.append(z[k, col].sum()); W.append((u, no))
    return np.array(A), np.array(Y), W
def profile(*a, **k):
    """mean rate of the counter in every bin of time since the start (before the end), by least squares over the intervals"""
    A, Y, W = rows(*a, **k); return np.linalg.solve(A.T @ A + 1e4 * np.eye(A.shape[1]), A.T @ Y), len(Y)
ED = [-52, -39, -26, -13, 0, 13, 26, 39, 52, 78, 104, 130, 156, 182, 208, 234, 260, 286, 312, 338, 364]
if __name__ == "__main__":
    D = pickle.load(open(sys.argv[1], "rb")); kernel = sys.argv[2]; jobs = sys.argv[3:] or ["ComputeBasic:GtiReadThroughput"]; vs = D.get("versions", [""])
    for j in jobs:
        st, cs = j.split(":"); x = D[st]; names = [k[0] for k in x["k"]]; S = align(x)
        for ver, nm in enumerate(vs):
            d = [b - a for *_, K, vr in S for a, b, n, q in K if n == kernel and vr == ver]; q = [q for *_, K, vr in S for a, b, n, q in K if n == kernel and vr == ver]
            print(f"{nm} {st}: {kernel} {len(d)} runs, us at 0 10 50 90 100%: {np.round(np.percentile(d, [0, 10, 50, 90, 100]) / 1e3)}; fit {np.round(np.percentile(q, [0, 10, 50, 90, 100]), 2)}")
        for c in cs.split(","):
            col = [i for i, n in enumerate(names) if n.startswith(c)]; print("  ", c, len(col), "\n      " + " " * 20 + " ".join(f"{a:5d}" for a in ED[:-1]))
            for end in (False, True):
                for ver, nm in enumerate(vs): r, n = profile(S, kernel, col, ED, end, ver=ver); f = 100 if abs(r).max() < 3 else 1; print(f"      {nm:8s}" + ("before end  " if end else "since start ") + " ".join(f"{v * f:5.1f}" for v in r), n)
