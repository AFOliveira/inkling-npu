"""Conversations with guessing, stops and cuts; compare the live state with replays of the same tokens. Saves cases that differ."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); import chat; from gpu import open_engine
c = chat.Chat(open_engine("models/i4cw", verbose=False), temp=.7, seed=int(sys.argv[1])); e = c.e; kept, last = [], []; run, commit = e.run, e.commit; e.run = lambda t: (last.__setitem__(slice(None), t), run(t))[1]; e.commit = lambda k: (kept.extend(last[:k]), commit(k))[1]
ls = lambda x: (lambda y: y - np.logaddexp.reduce(y))(np.tanh(x.astype(np.float64) / 30) * 30); kl = lambda p, q: (np.exp(p) * (p - q)).sum(); rng = np.random.default_rng(0); Q = ["My cat is called Biscoito. Write a Python function that counts words in a file.", "Count from 1 to 40 in words.", "What is my cat called? One word."]; bad = 0; t0 = time.time(); n = 0
def predict(x): e.forward(x[:-6], False); y = [ls(q) for q in e.check(x[-6:])]; e.commit(6); return y
def replay(seq, x, cuts): e.reset(); [e.prefill(seq[a:b]) for a, b in zip([0, *cuts], [*cuts, len(seq)]) if b > a]; return predict(x)
while time.time() - t0 < 75:
    c.reset(); kept.clear()
    for q, m, st in zip(Q, (30, 60, 12), (None, 12, None)):
        for i, _ in enumerate(c.reply(q, m)):
            if i == st: c.stop = True
    x = c.pending + [c.t["message_user"], c.t["content_text"]] + c.text("Tell me something nice about autumn"); seq = kept[:e.n]; a = predict(x); b = replay(seq, x, []); d = [kl(q, p) for p, q in zip(a, b)]; n += 1
    if max(d) > .1:
        bad += 1; i = int(np.argmax(d)); print(f"case {n}: {len(seq)} tokens, KL {np.round(d, 3)}"); R = [replay(seq, x, sorted(rng.integers(1, len(seq), 3).tolist())) for _ in range(5)]; print("   replays with other splits against the first replay:", [round(max(kl(q, p) for p, q in zip(r, b)), 4) for r in R], " live state against them:", [round(max(kl(q, p) for p, q in zip(a, r)), 4) for r in R]); np.savez(f"cache/case_{sys.argv[1]}_{n}.npz", seq=seq, x=x, a=np.stack(a), b=np.stack(b))
print(n, "conversations,", bad, "differ")
