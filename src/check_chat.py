"""Conversation state after guessing, a cut-off answer and a stopped answer: the kept tokens replayed into a fresh context must predict the same."""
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
a = predict(); seq = kept[:n]; assert len(seq) == n, (len(seq), n); e.reset(); e.prefill(seq); b = predict()
kl = [round(float((np.exp(q) * (q - p)).sum()), 4) for p, q in zip(a, b)]; print(f"{n} tokens kept; predictions over a new sentence versus a fresh replay: KL {kl}, confidence of the top token {[round(float(np.exp(q.max())), 2) for q in b]}, same top token {[bool(p.argmax() == q.argmax()) for p, q in zip(a, b)]}")
sys.exit(int(max(kl) > (0 if how == "start" else .1)))      # the GPU engine: to the bit
