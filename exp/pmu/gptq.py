# INT4 rounding that knows the inputs (GPTQ): columns are rounded one after another, and each one's error is made up for by those still to come, weighted by how
# the real inputs go together (X'X from m29_cal). Scales: one per 48 columns in the layout of host.c int4_rows (lane l of 16 over 3 blocks of 256 columns).
# Run with .venv-ref (torch). args: o|v|u ... -> exp/pmu/out/gptq_{part}.npy: scale index-free fake-quantised rows as INT8-scale floats are not kept, only nibbles and scales
import torch, numpy as np, json, sys, time; torch.set_num_threads(14); H, NV = 2304, 200058; idx = json.load(open("models/i4cw/rest.json")); raw = np.memmap("models/i4cw/rest.bin", np.int8, "r"); O = "exp/pmu/out/"
def group(cols): c = np.arange(cols); return torch.from_numpy(c // 768 * 16 + c % 16)             # which scale a column belongs to
def scales(W, G, ng, d):
    """best of 16 scales per row and group by error weighted with the inputs' sizes d"""
    S = torch.empty(len(W), ng)
    for g in range(ng):
        c = torch.nonzero(G == g).ravel(); w = W[:, c]; top = w.abs().amax(1).clamp(min=1e-9); best = torch.full((len(W),), 1e30)
        for k in range(16): s = top / 7.5 * (1 - .05 * k); q = (w / s[:, None]).round().clamp(-8, 7) * s[:, None]; e = ((q - w) ** 2 * d[c]).sum(1); m = e < best; best[m] = e[m]; S[m, g] = s[m]
    return S
def gptq(W, C, damp=.01, block=128):
    """W rows x cols (float), C = X'X. Returns nibbles, scales, and the output error relative to plain rounding"""
    n = W.shape[1]; G = group(n); d = C.diagonal().clone(); d[d == 0] = d.mean(); S = scales(W, G, n // 48, d); order = torch.argsort(d, descending=True); C = C[order][:, order].double(); C.diagonal().add_(damp * d.mean().double())
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(C)), upper=True).float(); w = W[:, order].clone(); Q = torch.empty_like(w); g = G[order]
    for a in range(0, n, block):
        b = min(n, a + block); E = torch.empty(len(w), b - a)
        for j in range(a, b): s = S[:, g[j]]; q = (w[:, j] / s).round().clamp(-8, 7); e = (w[:, j] - q * s) / U[j, j]; w[:, j:b] -= e[:, None] * U[j, j:b]; Q[:, j] = q; E[:, j - a] = e
        w[:, b:] -= E @ U[a:b, b:]
    out = torch.empty_like(Q); out[:, order] = Q; return out, S, G
def err(D, C): return float(((D @ C) * D).sum())
def one(W, C): c = W.shape[1]; q, s, G = gptq(W, C); s0 = scales(W, G, c // 48, torch.ones(c)); p = (W / s0[:, G]).round().clamp(-8, 7) * s0[:, G]; return q.to(torch.int8).numpy(), s.numpy(), err(q * s[:, G] - W, C), err(p - W, C)
for part in sys.argv[1:]:
    t = time.time(); HS = np.load(O + f"hess_{part}.npy", mmap_mode="r"); r, c = dict(o=(H, 3072), v=(1024, H), u=(NV, H))[part]; QA, SA, R = [], [], []; step = r if part != "u" else 16384       # the output layer in slices: whole it takes 12 GB
    for l in range(24 if part != "u" else 1):
        w8 = raw[idx["Wu" if part == "u" else f"{l}.W{part}"][0]:][:r * c].reshape(r, c); C = torch.from_numpy(np.array(HS[l] if part != "u" else HS)); C /= C.diagonal().mean(); x = [one(torch.from_numpy(np.array(w8[a:a + step])).float(), C) for a in range(0, r, step)]
        QA.append(np.concatenate([y[0] for y in x])); SA.append(np.concatenate([y[1] for y in x])); R.append((sum(y[2] for y in x) / sum(y[3] for y in x)) ** .5)
    np.savez(O + f"gptq_{part}.npz", q=np.stack(QA), s=np.stack(SA)); print(f"{part}: error of the outputs {np.mean(R):.3f} of plain rounding's ({min(R):.3f} to {max(R):.3f}), {time.time()-t:.0f} s", flush=True)
