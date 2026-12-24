# NPU mode: is the state after a guessed conversation worse than the ordinary differences between two ways of grouping the same tokens? args: seeds
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import sys, time, numpy as np; sys.path[:0] = ["src"]; import chat; from gpu import open_engine
e = open_engine("models/i4cw", gpu=False, verbose=False); ls = lambda x: (lambda y: y - np.logaddexp.reduce(y))(np.tanh(x.astype(np.float64) / 30) * 30); how = "start" if hasattr(e, "start") else "run"; run, commit = getattr(e, how), e.commit; kept, last = [], []
setattr(e, how, lambda t, *a: (last.__setitem__(slice(None), t), run(t, *a))[1]); e.commit = lambda k: (kept.extend(last[:k]), commit(k))[1]; kl = lambda A, B: [round(float((np.exp(q) * (q - p)).sum()), 3) for p, q in zip(A, B)]
for seed in map(int, sys.argv[1].split(",")):
    c = chat.Chat(e, temp=.7, seed=seed); kept.clear()
    for q, m in (("My cat is called Biscoito. Write a Python function that counts words in a file.", 45), ("Count from 1 to 40 in words.", 24), ("What is my cat called? One word.", 20)): t = "".join(x for _, x in c.reply(q, m))
    x = c.pending + [c.t["message_user"], c.t["content_text"]] + c.text("Tell me something nice about autumn"); n = e.n
    def predict(): e.forward(x[:-6], False); y = [ls(q) for q in e.check(x[-6:])]; e.commit(6); return y
    a = predict(); seq = kept[:n]; e.reset(); e.prefill(seq); b = predict(); e.reset(); [e.forward([k], False) for k in seq]; d = predict(); e.reset(); r = np.random.default_rng(seed); i = 0
    while i < n: k = int(min(r.integers(1, 9), n - i)); e.check(seq[i:i + k]); e.commit(k); i += k
    f = predict(); print(f"seed {seed}, {n} tokens, {t[:30]!r}\n   conversation - prefill {kl(a, b)}\n   conversation - singles {kl(a, d)}\n   prefill - singles      {kl(b, d)}\n   random pieces - singles {kl(f, d)}", flush=True)
