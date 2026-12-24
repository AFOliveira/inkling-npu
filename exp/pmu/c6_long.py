# at a longer context: the same 24 tokens in batches of 1, 3, 5, 8 and 24 must give the same logits to the bit (the bench itself only sees short contexts). args: versions
from tokenizers import Tokenizer
q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("cache/long.txt").read()[:9000]).ids; p = 900
for v in args or ["src"]:
    e = load(v); e.reset(); e.prefill(q[:p]); e.mark(); ref = None; res = []
    for T in (1, 3, 5, 8, 24):
        e.rewind(p); y = []
        for i in range(0, 24, T):
            t = q[p + i:p + min(24, i + T)]; e.run(t)
            for k in range(0, len(t), 8): m = min(8, len(t) - k); e.head(k, m); y.append(e.LG[:m].copy())
            e.commit(len(t))
        y = np.concatenate(y); ref = y if ref is None else ref; res.append(f"{T}: {'same' if np.array_equal(y, ref) else 'DIFFERENT %.3f' % np.abs(y.astype(np.float32) - ref).max()}")
    print(v, " ".join(res))
