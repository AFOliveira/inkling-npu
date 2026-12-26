# whole engine on real text: the same tokens in batches of 1, 8, 40 and 64 give the same logits to the bit, also where the kernels change (2,000, 2,200, 7,000 and 9,000). args: version positions,..
import ctypes; exec(open("exp/pmu/c_long_patch.py").read()); from tokenizers import Tokenizer; L = base.L; T0 = pc(); tk = Tokenizer.from_file("models/src/tokenizer.json"); q = tk.encode(open("cache/long.txt").read() + open("/usr/lib/python3.12/argparse.py").read()).ids; e = load(args[0]); e.reset(); bad = 0
def some(p, n, T):
    y = []
    for i in range(0, n, T):
        t = q[p + i:p + min(n, i + T)]; e.run(t)
        for k in range(0, len(t), 8): m = min(8, len(t) - k); e.head(k, m); y.append(e.LG[:m].copy())
        e.commit(len(t))
    return np.concatenate(y)
for p in map(int, args[1].split(",")):
    p -= 24; e.prefill(q[e.n:p]); e.mark(); ref = some(p, 48, 1); assert np.isfinite(ref[:, :1000]).all()
    for T in (2, 4, 8, 33, 48): e.rewind(p); y = some(p, 48, T); same = np.array_equal(y, ref); bad += not same; same or print(f"at {p}: batches of {T} DIFFERENT, {np.abs(y.astype(np.float32) - ref).max():.3f}")
    print(f"tokens {p}..{p + 47}: singly and in batches of 2, 4, 8, 33, 48: {'identical' if not bad else 'NOT identical'}   {pc()-T0:.0f} s", flush=True)
e.reset(); n = 0; r = np.random.default_rng(0)
while n < p: k = min(p - n, int(r.integers(1, 257))); e.forward(q[n:n + k], False); n += k
same = np.array_equal(some(p, 48, 48), ref); print(f"all {p} tokens read again in pieces of random length: {'identical' if same else 'DIFFERENT'}   {pc()-T0:.0f} s")
