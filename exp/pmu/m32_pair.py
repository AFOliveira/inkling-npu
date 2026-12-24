# loss of versions on ~4,500 held-out tokens, token by token against the first one. args: versions, or set2 first for other texts
from tokenizers import Tokenizer; import re; tk = Tokenizer.from_file("models/src/tokenizer.json"); src = open("exp/pmu/m17_pair.py").read(); m_ = lambda n: re.search(n + r' = """(.*?)"""', src, re.S).group(1); AP = open("/usr/lib/python3.12/argparse.py").read(); LT = open("cache/long.txt").read()
texts = [LT[:3200], LT[8000:11200], LT[14000:17200], open("/usr/lib/python3.12/heapq.py").read()[5200:8400], AP[20000:23200], AP[60000:63200], m_("pt"), m_("ma"), open("src/gpu.c").read()[2000:4600]]; 
if args[0] == "set2": args = args[1:]; R_ = lambda f, a: open("/usr/lib/python3.12/" + f).read()[a:a + 3200]; texts = [LT[4000:7200], LT[22000:25200], LT[30000:33200], R_("json/decoder.py", 3000), R_("tarfile.py", 30000), R_("statistics.py", 6000), R_("subprocess.py", 9000), R_("typing.py", 40000), R_("ast.py", 20000)]
seq = [tk.encode(x).ids for x in texts]; seq = [q[:min(577, (len(q) - 1) // 64 * 64 + 1)] for q in seq]
def run(e):
    for q in seq:
        e.reset()
        for i in range(0, len(q) - 1, 64):
            e.run(q[i:i + 64]); y = np.concatenate([(e.head(k, 8), e.LG[:8, :200058].copy())[1] for k in range(0, 64, 8)]); e.commit(64); x = np.tanh(y.astype(np.float32) / 30) * 30; m = x.max(-1, keepdims=True); yield (x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))), np.array(q[i + 1:i + 65])
ref = None
for v in args:
    t = pc(); K, De, A, Ls = [], [], [], []; new = []; j = np.arange(64)
    for i, (q, t_) in enumerate(run(load(v))):
        if ref is None: new.append(q.astype(np.float16)); Ls.append(-q[j, t_]); continue
        p = ref[i].astype(np.float32); K.append((np.exp(p) * (p - q)).sum(-1)); De.append(p[j, t_] - q[j, t_]); A.append(p.argmax(-1) == q.argmax(-1))
    if ref is None: ref = new; print(f"{v}: {64 * len(ref)} tokens, loss {np.mean(Ls):.4f} ({pc()-t:.0f} s)"); continue
    K, De = np.concatenate(K), np.concatenate(De); print(f"{v:8s} KL to {args[0]} mean {K.mean():.5f} median {np.median(K):.5f} 99% {np.quantile(K, .99):.3f}; loss change {De.mean():+.4f} ±{De.std() / len(De) ** .5:.4f}; same top token {np.mean(A)*100:.1f}%  ({pc()-t:.0f} s)", flush=True)
