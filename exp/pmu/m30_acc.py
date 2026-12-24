# accuracy of new roundings of o, v, u (gptq.py) on ~4,500 held-out tokens, pairwise against the INT8 the engine uses now, and against the text itself. args: "o" "ov" "u" ...; a trailing 0: plain rounding
from tokenizers import Tokenizer; import re; LB = base.L; raw = np.memmap("models/i4cw/rest.bin", np.int8, "r"); idx = json.load(open("models/i4cw/rest.json")); tk = Tokenizer.from_file("models/src/tokenizer.json"); src = open("exp/pmu/m17_pair.py").read(); m_ = lambda n: re.search(n + r' = """(.*?)"""', src, re.S).group(1); AP = open("/usr/lib/python3.12/argparse.py").read(); LT = open("cache/long.txt").read()
texts = [LT[:3200], LT[8000:11200], LT[14000:17200], open("/usr/lib/python3.12/heapq.py").read()[5200:8400], AP[20000:23200], AP[60000:63200], m_("pt"), m_("ma"), open("src/gpu.c").read()[2000:4600]]; seq = [tk.encode(x).ids for x in texts]; seq = [q[:min(577, (len(q) - 1) // 64 * 64 + 1)] for q in seq]
e = load("src"); cap = lambda x: np.tanh(x.astype(np.float32) / 30) * 30; H = 2304
def lsm(x): m = x.max(-1, keepdims=True); return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))
def run():
    """per text: log-probabilities as fp16 (the best 256 and the right token would do, but the whole is simplest)"""
    for q in seq:
        e.reset()
        for i in range(0, len(q) - 1, 64):
            e.run(q[i:i + 64]); y = np.concatenate([(e.head(k, 8), e.LG[:8, :200058].copy())[1] for k in range(0, 64, 8)]); e.commit(64); yield lsm(cap(y)), np.array(q[i + 1:i + 65])
def rows(part, l): n, r, c = dict(o=(f"{l}.Wo", H, 3072), v=(f"{l}.Wv", 1024, H), u=("Wu", 200058, H))[part]; return np.ascontiguousarray(raw[idx[n][0]:][:r * c]).reshape(r, c)
def put(part, l, a): a = np.ascontiguousarray(a, np.int8); e.ok(LB.g_copy({"o": lambda: e.AW[l] + 1888 * 4992 + 1024 * H, "v": lambda: e.AW[l] + 1888 * 4992, "u": lambda: base.WU}[part](), a.ctypes.data, a.nbytes))
if not hasattr(base, "ref30"): t = pc(); base.ref30 = [(p.astype(np.float16), t_) for p, t_ in run()]; print(f"{64 * len(base.ref30)} tokens, loss as it is {-np.mean([p[np.arange(64), t_].mean() for p, t_ in base.ref30]):.4f} ({pc()-t:.0f} s)")
for cfg in args:
    t = pc(); parts = [p for p in "ovu" if p in cfg]
    for p in parts:
        z = np.load(f"exp/pmu/out/gptq_{p}.npz" if "0" not in cfg else f"exp/pmu/out/plain_{p}.npz"); Q, S = z["q"], z["s"]; g = np.arange(Q.shape[-1]); g = g // 768 * 16 + g % 16
        for l in range(len(Q)): put(p, l, np.concatenate([np.clip(np.rint(Q[l, a:a + 20000] * S[l, a:a + 20000][:, g]), -127, 127).astype(np.int8) for a in range(0, len(Q[l]), 20000)]))
    try:
        K, De, A, per = [], [], [], []
        for (q, t_), (p, _) in zip(run(), base.ref30): p = p.astype(np.float32); K.append((np.exp(p) * (p - q)).sum(-1)); j = np.arange(64); De.append(p[j, t_] - q[j, t_]); A.append(p.argmax(-1) == q.argmax(-1))
    finally:
        for p in parts: [put(p, l, rows(p, l)) for l in range(24 if p != "u" else 1)]
    K, De = np.concatenate(K), np.concatenate(De); print(f"{cfg:5s} KL to INT8 mean {K.mean():.5f} median {np.median(K):.5f} 99% {np.quantile(K, .99):.3f}; loss change {De.mean():+.4f} ±{De.std() / len(De) ** .5:.4f}; same top token {np.mean(A)*100:.1f}%  ({pc()-t:.0f} s)")
