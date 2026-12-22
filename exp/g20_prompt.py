import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, numpy as np; sys.path.insert(0, "src"); import chat; from gpu import open_engine
c = chat.Chat(open_engine("models/i4cw", 4096, verbose=False), temp=0); ids = c.text(open("cache/long.txt").read()); fact = "The key to the boathouse is under the blue flowerpot."; fil = "The weather in the valley was mild that year, and the farmers brought in the harvest early. Many of them repaired their barns before the first frost came. "
q = f"Document:\n{fact}\n{c.T.decode(ids[:100])}\n\nQuestion: where is the key to the boathouse?"; p = c.prompt(q); y = [int(c.e.prefill(p, raw=True).argmax())]
while len(y) < 24: y.append(int(c.e.forward([y[-1]], raw=True).argmax()))
np.savez("cache/recall_prompt.npz", p=p, y=y); print("ours:", repr(c.T.decode(y)))
for n in (60, 115): c.reset(); a = "".join(x for _, x in c.reply(fact + " " + fil * n + "\n\nQuestion: where is the key to the boathouse?", 30)); print(c.stats["prompt"], "tokens of prose:", repr(a.strip()))
