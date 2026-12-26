# loss on real text far back. args: version from to -> exp/pmu/out/loss_VERSION.npz
exec(open("exp/pmu/c_long_patch.py").read()); from tokenizers import Tokenizer; tk = Tokenizer.from_file("models/src/tokenizer.json"); LP = "/usr/lib/python3.12/"; a, b = int(args[1]), int(args[2]); q = tk.encode(open("cache/long.txt").read() + "\n\n".join(open(LP + f).read() for f in ("argparse.py", "tarfile.py"))).ids[:b + 1]; e = load(args[0]); e.reset(); t = pc(); e.prefill(q[:a]); N, A = [], []
for i in range(a, b, 32):
    y = np.tanh(e.check(q[i:i + 32]).astype(np.float32) / 30) * 30; e.commit(32); y = y.astype(np.float64); N.append(np.logaddexp.reduce(y, 1) - y[np.arange(32), q[i + 1:i + 33]]); A.append(y.argmax(1))
N, A = map(np.concatenate, (N, A)); np.savez(f"exp/pmu/out/loss_{args[0]}.npz", N=N, A=A, q=q[a + 1:b + 1]); print(f"{args[0]}: loss {N.mean():.4f} on tokens {a}..{b} in {pc()-t:.0f} s")
