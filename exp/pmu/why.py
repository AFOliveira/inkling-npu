"""What holds every kernel up: a table from the counters recorded by m54_counters.py.   python exp/pmu/why.py exp/pmu/out/oa_VERSION_TOKENS_POSITION.pkl [kernels at least this many % of the step]
Kernels that run at the same time are shown together (a+b). occ: threads loaded, act/stal: engines working or waiting, fpu/em: their two arithmetic pipes, GB/s read from memory, L3/L1: cache traffic and hits,
sbid: waiting for a message (memory) or a long instruction, aluwr: for the result of the instruction before, barr: barrier, ifet: instructions, ctrl: jumps, Qfull: memory queue full"""
import os, sys, pickle; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np
from multiprocessing import Pool
def short(n): return n.rstrip("0123456789").rstrip("_") if n.split("_")[0] in ("out4", "rows4", "attnf") else n
def states(K):
    """K (start, end, name) -> pieces of time (start, end, names of everything running)"""
    ev = sorted([(a, 1, n) for a, b, n in K] + [(b, -1, n) for a, b, n in K]); on = {}; t = ev[0][0]; out = []
    for x, w, n in ev:
        if x > t: out.append((t, x, "+".join(sorted(on)) or "(nothing)")); t = x
        on[n] = on.get(n, 0) + w
        if not on[n]: del on[n]
    return out
def cut(P, most=6e7):
    """a long step in stretches of about 50 ms: the clock is set right several times during it"""
    n = max(1, round((P[-1][1] - P[0][0]) / most * 1.2)) if P[-1][1] - P[0][0] > most else 1; at = P[0][0] + (P[-1][1] - P[0][0]) * np.arange(1, n) / n; i = [0, *np.searchsorted([p[0] for p in P], at), len(P)]; return [P[a:b] for a, b in zip(i, i[1:]) if b > a]
def cover(P, s, e, ix, shift):
    """how long every state lasted inside every interval s..e, ns"""
    A = np.zeros((len(s), len(ix))); a, b = np.array([p[0] for p in P], float), np.array([p[1] for p in P], float); a, b = shift(a), shift(b); w = np.array([ix[p[2]] for p in P]); i, j = np.searchsorted(e, a, "right"), np.searchsorted(s, b, "left")
    n = np.maximum(j - i, 0); r = np.repeat(np.arange(len(P)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + i[r]; np.add.at(A, (k, w[r]), np.maximum(0, np.minimum(e[k], b[r]) - np.maximum(s[k], a[r]))); return A
def work(a):
    """one counter set: the report clock runs about 0.2% fast and is set right now and then, so every step (long ones: every 50 ms) gets its own shift at its start and end, the ones that explain the counters best"""
    st, x = a; t, d, v = x["t"], x["d"], x["v"].astype(np.float64); ok = (x["why"] == 1) & (d > 13000) & (d < 14000); t, d, v = t[ok], d[ok], v[ok]; K = [states([(a, b, short(n)) for a, b, n in y]) for y in x["K"]]; ix = {n: i for i, n in enumerate(sorted({p[2] for y in K for p in y}))}; AA, VV, fit, sh = [], [], [], []
    sig = [i for i, k in enumerate(x["k"]) if k[0].startswith("raw") or "Gti" in k[0]] or list(range(v.shape[1]))
    for P in (c for y in K for c in cut(y)):
        a0, b0 = P[0][0], P[-1][1]; m = (t > a0 - 1e6) & (t - d < b0 + 1e6); s, e, z = (t - d)[m], t[m], v[m]; y = z[:, sig]; y = y[:, y.std(0) > .05 * np.abs(y.mean(0))]; Y = y / y.std(0)
        if len(s) < 50: continue
        def r2(o0, o1):
            A = cover(P, s, e, ix, lambda q: q + o0 + (o1 - o0) * (q - a0) / (b0 - a0)); i = A.sum(1) > 0; B, C = A[i], Y[i]; q = np.linalg.solve(B.T @ B + 1e6 * np.eye(B.shape[1]), B.T @ C); return 1 - ((C - B @ q) ** 2).sum() / ((C - C.mean(0)) ** 2).sum(), A, i
        g = .0019 * (b0 - a0); o = max((r2(q, q + g)[0], q, q + g) for q in np.arange(-1e5, 2.4e6, 2.5e4))[1:]; w = 1.6e4
        while w > 2e3: o = max((r2(o[0] + i, o[1] + j)[0], o[0] + i, o[1] + j) for i in (-w, 0, w) for j in (-w, 0, w))[1:]; w /= 2
        q, A, i = r2(*o); AA.append(A[i]); VV.append(z[i]); fit.append(q); sh.append((round(o[0] / 1e3), round(o[1] / 1e3)))
    A, V = np.concatenate(AA), np.concatenate(VV); keep = A.sum(0) > 2e4; names = [n for n, k in zip(ix, keep) if k]; A = A[:, keep]; return st, names, np.linalg.solve(A.T @ A + 1e6 * np.eye(A.shape[1]), A.T @ V), x["k"], float(np.mean(fit)), A.sum(0) / len(K), sh
def table(f):
    D = pickle.load(open(f, "rb")); R = {}; T = {}
    with Pool(min(8, len(D))) as p:
        for st, names, r, k, fit, tm, sh in p.imap(work, D.items()):
            for n, x in zip(names, tm): T.setdefault(n, []).append(x / 1e6)
            for j, c in enumerate(k):
                if not c[0].startswith("raw"): R.setdefault(c[0], (dict(zip(names, r[:, j])), c, st, fit))
            if "-v" in sys.argv: print(f"{st}: {len(D[st]['t'])} intervals, explained {fit:.2f}, shifts {sh}", file=sys.stderr)
    return {n: float(np.sum(x)) / len(D) for n, x in T.items()}, R
if __name__ == "__main__":
    f = sys.argv[1]; least = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-v" else 1.; T, R = table(f); tot = sum(T.values()); pickle.dump((T, {k: (v[0], v[1]) for k, v in R.items()}), open(f.replace("oa_", "why_"), "wb"))
    g = lambda n, k: R[n][0].get(k, 0.) if n in R else float("nan"); mean = lambda pat, k: np.mean([R[n][0].get(k, 0.) for n in R if n.startswith(pat)] or [np.nan]); total = lambda pat, k: np.sum([R[n][0].get(k, 0.) for n in R if n.startswith(pat)] or [np.nan]); h = lambda a, b: 100 * a / b if b > 0 else float("nan")
    print(f"{f}: step {tot:.1f} ms\n" + "%-26s %7s | %4s %4s %4s | %4s %4s %4s %4s | %5s %5s %5s %5s %5s | %4s %5s %4s %4s %4s %5s %4s %4s | %5s %5s %4s %5s" % ("running", "ms", "occ", "act", "stal", "fpu", "em", "both", "send", "GB/s", "L3GBs", "L3hit", "L1GBs", "L1hit", "sbid", "aluwr", "barr", "ifet", "ctrl", "other", "hold", "pipe", "Qfull", "L3sta", "SQ", "MHz"))
    for k in sorted(T, key=lambda k: -T[k]):
        if T[k] < tot * least / 100: continue
        P = lambda n: 100 * g(n, k); m = lambda n: 100 * mean(n, k)
        print("%-26s %7.2f | %4.0f %4.0f %4.0f | %4.0f %4.0f %4.0f %4.0f | %5.1f %5.0f %5.0f %5.0f %5.0f | " % (k[:26], T[k], P("XveThreadOccupancy"), P("XveActive"), P("XveStall"), P("FpuActive"), P("EmActive"), P("XveFpuEmActive"), P("SendActive"), g("GtiReadThroughput", k), 64 * total("L3_READ_", k), h(total("L3_HIT_", k), total("L3_READ_", k)), 2 * 64 * total("LOAD_STORE_CACHE_ACCESS", k), h(total("LOAD_STORE_CACHE_HIT", k), total("LOAD_STORE_CACHE_ACCESS", k)))
            + "%4.0f %5.0f %4.0f %4.0f %4.0f %5.0f %4.0f %4.0f" % tuple(m(n) for n in ("XVE_STALL_SBID", "XVE_STALL_ALUWR", "XVE_STALL_BARRIER", "XVE_STALL_INSTFETCH", "XVE_STALL_CONTROL", "XVE_STALL_OTHER", "XVE_SHARED_FUNCTION", "XVE_STALL_PIPESTALL")) + " | %5.0f %5.0f %4.0f %5.0f" % (m("GPU_MEMORY_REQUEST_QUEUE_FULL"), m("L3_STALL_"), m("L3_SUPERQ_FULL"), 1e3 * g("GpuCoreClocks", k)))
