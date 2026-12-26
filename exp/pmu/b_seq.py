# two versions read the same text in batches of random size (mostly 1..8), with wrong guesses in between that are not kept; every logit must agree. args: versions A B [tokens]
from tokenizers import Tokenizer; A, B = load(args[0]), load(args[1]); N = int(args[2]) if len(args) > 2 else 2500; q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("/usr/lib/python3.12/argparse.py").read()).ids; r = np.random.default_rng(5); [e.reset() for e in (A, B)]; n = steps = bad = 0; t0 = pc(); cnt = {}; tm = [0., 0.]
while n < N and pc() - t0 < 100:
    T = int(r.integers(1, 9)) if r.random() < .93 else int(r.integers(9, 257)); keep = int(r.integers(1, T + 1)); x = q[n:n + keep] + r.integers(0, 199000, T - keep).tolist(); y = []
    for i, e in enumerate((A, B)): t = pc(); e.run(x); tm[i] += pc() - t; m = min(T, 8); e.head(max(0, keep - m), min(m, keep)); y.append(e.LG[:min(m, keep)].copy()); e.commit(keep)
    bad += not np.array_equal(*y); steps += 1; n += keep; cnt[min(T, 9)] = cnt.get(min(T, 9), 0) + 1
print(f"{steps} batches, {n} tokens, sizes {dict(sorted(cnt.items()))} (9: larger): {bad} differ; {tm[0]:.1f} s against {tm[1]:.1f} s")
