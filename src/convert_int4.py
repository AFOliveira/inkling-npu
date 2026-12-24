"""Attention matrices and output layer INT8 -> INT4 for the GPU engine: models/i4cw/int4.bin.
Plain rounding costs quality in three of the six (loss +0.015 for the attention output alone), so this one knows the inputs (GPTQ): columns are rounded one after
another, and each one's error is made up for by those still to come, weighted by how the real inputs go together. Two steps, about 15 minutes in all:
  collect   runs ~20,000 tokens of text and code from this computer's own documentation through the model and adds up X'X of every matrix's inputs (needs the GPU)
  round     rounds the matrices with them and writes int4.bin (CPU)
Without arguments: both, each in its own process. Finished sums are kept in models/i4cw/inputs/ and used again."""
import os, sys, json, glob, re, random, time, subprocess, ctypes, threading, numpy as np; from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); P = os.path.join(os.path.dirname(HERE), "models/i4cw/"); D = P + "inputs/"; H, NV = 2304, 200058; f32 = np.float32
def texts(tk, limit=320):
    """Portuguese, English and code as token ids, and a few of the model's own chat answers if there are any"""
    random.seed(1); T = []; strip = lambda s: re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", re.sub(r"<[^>]+>", " ", s))).strip()
    def take(n, k, clean, *pat):
        fs = [f for p in pat for f in sorted(glob.glob(p, recursive=True)) if not f.endswith(".gz") and os.path.isfile(f)]; random.shuffle(fs); m = 0
        for f in fs:
            if m == n: break
            s = open(f, errors="ignore").read(); s = strip(s) if clean else s
            if len(s) > 1500: o = random.randrange(max(1, len(s) - k)); T.append(tk.encode(s[o:o + k]).ids[:limit]); m += 1
    take(18, 2400, True, "/usr/share/help*/pt*/**/*.page", "/usr/share/help*/pt*/**/*.xml", "/usr/share/help*/pt*/**/*.docbook"); take(14, 2400, False, "/usr/lib/python3*/*.py"); take(6, 2400, False, "/usr/include/*.h")
    take(6, 2400, False, "/usr/share/perl/5*/*.pm", "/usr/share/bash-completion/completions/*"); take(16, 2600, True, "/usr/share/doc/**/README*", "/usr/share/help*/C/**/*.page")
    for f in (P + "../../cache/gen.npz", P + "../../cache/gen2.npz"):
        if os.path.exists(f): z = np.load(f); T.extend(z[k].tolist()[:limit] for k in z.files if k.endswith("_ids"))
    return T
def collect():
    from gpu import GpuEngine; from runtime import LAYERS; from tokenizers import Tokenizer
    e = GpuEngine(P[:-1], 1024, draft=False, grab=True); T = texts(Tokenizer.from_file(P + "../src/tokenizer.json")); Z = 256; pool = ThreadPoolExecutor(10); W = dict(q=H, k=H, v=H, o=3072); S = {p: np.zeros((24, w, w), f32) for p, w in W.items()}; B = {p: np.zeros((48, Z, w), f32) for p, w in W.items()}; SU, BU = np.zeros((H, H), f32), np.zeros((Z, H), f32); m = n = 0; t0 = time.time()
    def keep(v, k):
        for j, p in enumerate("qkvo"): B[p][v, m:m + k] = e.seen[p][v, :k]
    def fold(l):
        for v in range(48):
            if LAYERS[v] == l:
                for p in S: b = B[p][v, :m]; S[p][l] += b.T @ b
    def flush():
        nonlocal m, SU
        list(pool.map(fold, range(24))); SU += BU[:m].T @ BU[:m]; m = 0
    for j, q in enumerate(T):
        e.reset(); print(f"\r{j}/{len(T)} texts, {n} tokens, {time.time()-t0:.0f} s", end="", file=sys.stderr)
        for i in range(0, len(q), 64):
            t = q[i:i + 64]
            if m + len(t) > Z: flush()
            e.run(t); BU[m:m + len(t)] = e.XH[:len(t)]; list(pool.map(lambda v: keep(v, len(t)), range(48))); m += len(t); e.commit(len(t)); n += len(t)
    flush(); os.makedirs(D, exist_ok=True); [np.save(D + p, a) for p, a in (*S.items(), ("u", SU))]; print(f"\n{n} tokens", file=sys.stderr); os._exit(0)
def scales(W, d):
    """a scale per row and 48 columns (lane l of 16 over 3 blocks of 256), the best of 16 by the error weighted with the inputs' sizes d"""
    r, c = W.shape; g = np.arange(c); g = g // 768 * 16 + g % 16; S = np.empty((r, c // 48), f32)
    for i in range(c // 48):
        w, dd = W[:, g == i], d[g == i]; top = np.maximum(np.abs(w).max(1), 1e-9); best = np.full(r, 1e30, f32)
        for k in range(16): s = top / 7.5 * (1 - .05 * k); q = np.clip(np.rint(w / s[:, None]), -8, 7) * s[:, None] - w; e = (q * q) @ dd; b = e < best; best[b] = e[b]; S[b, i] = s[b]
    return S, g
class Inputs:
    """what the rounding needs to know about a matrix's inputs, from X'X: order of the columns (largest inputs first) and the factor of the inverse"""
    def __init__(s, C):
        C = np.array(C, np.float64); C /= C.diagonal().mean(); s.C = C.astype(f32); s.d = s.C.diagonal().copy(); s.order = np.argsort(-s.d); C = C[s.order][:, s.order]; C[np.diag_indices(len(C))] += .01
        s.U = np.linalg.cholesky(np.linalg.inv(C)).T.astype(f32)
def rounded(W, X, block=128):
    """nibbles and scales of the rows W, and the squared error of the outputs, also of plain rounding"""
    W = W.astype(f32); n = W.shape[1]; S, g = scales(W, X.d); w = W[:, X.order]; g_ = g[X.order]; Q = np.empty(w.shape, np.int8); U = X.U
    for a in range(0, n, block):
        b = min(n, a + block); E = np.empty((len(w), b - a), f32)
        for j in range(a, b): s = S[:, g_[j]]; q = np.clip(np.rint(w[:, j] / s), -8, 7); e = (w[:, j] - q * s) / U[j, j]; w[:, j:b] -= np.outer(e, U[j, j:b]); Q[:, j] = q; E[:, j - a] = e
        w[:, b:] -= E @ U[a:b, b:]
    q = np.empty_like(Q); q[:, X.order] = Q; s0, _ = scales(W, np.ones(n, f32)); err = lambda D: float(((D @ X.C) * D).sum()); return q, S, err(q * S[:, g] - W), err(np.clip(np.rint(W / s0[:, g]), -8, 7) * s0[:, g] - W)
def round_all():
    import runtime as R; from runtime import ptr; idx = json.load(open(P + "rest.json")); raw = np.memmap(P + "rest.bin", np.uint8, "r"); t0 = time.time(); I = {p: np.load(D + p + ".npy", mmap_mode="r") for p in "qkvou"}; pool = ThreadPoolExecutor(6)
    def get(k): o, d, sh = idx[k]; n = int(np.prod(sh)); return np.asarray(raw[o:o + n * np.dtype(d).itemsize].view(d)).reshape(sh)
    def pack(W, sc, X, cols, step=1024, lanes=False):
        x = list(pool.map(lambda a: rounded(W[a:a + step], X), range(0, len(W), step))); q, s = np.concatenate([y[0] for y in x]), np.concatenate([y[1] for y in x]); o = np.empty(len(W) // 4 * (2 * cols + cols // 12 * 2), np.uint8); sc = np.ascontiguousarray(sc, f32); R.LIB.int4_pack(ptr(q), ptr(s), ptr(sc), len(q), cols, int(lanes), ptr(o)); return o, (sum(y[2] for y in x) / sum(y[3] for y in x)) ** .5
    with open(P + "int4.bin.new", "wb") as f:
        E = []
        for l in range(24):
            rows = lambda *n: np.concatenate([get(f"{l}.{k}").reshape(-1, H) for k in n]); sc = R.attention_scales(get, l); e = []
            for p, W, s in (("q", rows("Wq", "Wg", "Wr"), sc[:6528]), ("k", rows("Wk"), sc[6528:7552]), ("v", rows("Wv"), sc[7552:8576]), ("o", get(f"{l}.Wo").reshape(H, 3072), sc[8576:])): o, r = pack(W, s, Inputs(I[p][l]), W.shape[1], lanes=p != "o"); f.write(o.data); e.append(r)
            E.append(e); print(f"\rlayer {l + 1} of 24, {time.time()-t0:.0f} s", end="", file=sys.stderr)
        W = np.zeros((NV + 2, H), np.int8); W[:NV] = get("Wu"); s = np.zeros(NV + 2, f32); s[:NV] = get("Wu.s")[:, 0] * 16; X = Inputs(I["u"]); e = []
        for a in range(0, NV + 2, 32768): o, r = pack(W[a:a + 32768], s[a:a + 32768], X, H, 4096); f.write(o.data); e.append(r)
    os.replace(P + "int4.bin.new", P + "int4.bin"); print(f"\nint4.bin in {time.time()-t0:.0f} s. Error of the outputs compared with plain rounding: " + ", ".join(f"{n} {x:.2f}" for n, x in zip(("q g r", "k", "v", "o"), np.mean(E, 0))) + f", output layer {np.mean(e):.2f}")
if __name__ == "__main__":
    if len(sys.argv) > 1: dict(collect=collect, round=round_all)[sys.argv[1]](); sys.exit()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2")
    if not all(os.path.exists(D + p + ".npy") for p in "qkvou"): subprocess.run([sys.executable, __file__, "collect"], check=True, env=dict(env, OPENBLAS_NUM_THREADS="1"))
    subprocess.run([sys.executable, __file__, "round"], check=True, env=env)
