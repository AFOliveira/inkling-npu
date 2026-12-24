"""Conversation state after guessing, a cut-off answer and a stopped answer: the kept tokens replayed into a fresh context must predict the same. FAULT=1 leaves one token out: must fail."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import chat; from gpu import open_engine
c = chat.Chat(open_engine("models/i4cw", gpu="NPU_ONLY" not in os.environ), temp=.7, seed=5); e = c.e; kept, last = [], []; how = "start" if hasattr(e, "start") else "run"; run, commit = getattr(e, how), e.commit; setattr(e, how, lambda t, *a: (last.__setitem__(slice(None), t), run(t, *a))[1]); e.commit = lambda k: (kept.extend(last[:k]), commit(k))[1]
def turn(q, m, stop=None):
    t = ""
    for i, (_, x) in enumerate(c.reply(q, m)):
        t += x
        if stop and i == stop: c.stop = True
    print(f"  {q[:60]!r} -> {t[:110]!r} ({c.stats['new']} tokens, batches {dict(sorted(c.count.items()))})")
turn("My cat is called Biscoito. Write a Python function that counts words in a file.", 45); turn("Count from 1 to 40 in words.", 100, stop=20); turn("What is my cat called? One word.", 20)
ls = lambda x: (lambda y: y - np.logaddexp.reduce(y))(np.tanh(x.astype(np.float64) / 30) * 30); x = c.pending + [c.t["message_user"], c.t["content_text"]] + c.text("Tell me something nice about autumn"); n = e.n
def predict(): e.forward(x[:-6], False); y = [ls(q) for q in e.check(x[-6:])]; e.commit(6); return y
keys = lambda: np.stack([np.array(e.kv[v][e.P0][0].data[:, :n], np.float32) for v in range(48)]); a, A = predict(), None if how == "start" else keys(); seq = kept[:n]; assert len(seq) == n, (len(seq), n); seq = seq[:60] + seq[61:] if "FAULT" in os.environ else seq; e.reset(); e.prefill(seq); b = predict()
kl = [round(float((np.exp(q) * (q - p)).sum()), 4) for p, q in zip(a, b)]; print(f"{n} tokens kept; predictions over a new sentence versus a fresh replay: KL {kl}, confidence of the top token {[round(float(np.exp(q.max())), 2) for q in b]}, same top token {[bool(p.argmax() == q.argmax()) for p, q in zip(a, b)]}")
if how == "start": sys.exit(int(max(kl) > 0))      # the GPU engine: to the bit
# The NPU rounds differently in every grouping, and one tipped tie between experts is worth a KL of 0.3 or 1 (exp/pmu/m49_npu_state.py). So compare the cached keys position by
# position: in the first layer they depend on the last few tokens alone and must agree (a missing token: 1.4); deeper down rounding adds up, there the median counts
B = keys(); z = np.sqrt(((A - B) ** 2).sum((1, 3)) / (B ** 2).sum((1, 3))); print(f"cached keys, relative difference per position: first layer at most {z[0].max():.4f}, all layers median {np.median(z):.3f}"); sys.exit(int(z[0].max() > .01 or np.median(z) > .15))
