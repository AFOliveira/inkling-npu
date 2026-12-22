"""Same long prompt on either engine: logits near the end, for comparison. argv: gpu|npu, tokens of filler"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, numpy as np; sys.path.insert(0, "src"); import chat; from gpu import open_engine
k = sys.argv[1]; n = int(sys.argv[2]); c = chat.Chat(open_engine("models/i4cw", 4096, gpu=k == "gpu", verbose=False, draft=False), temp=0, guess=False); e = c.e; ids = c.text(open("cache/long.txt").read()); body = c.T.decode((ids * 3)[:n]); t = time.time()
p = c.prompt(f"Remember this: the key to the boathouse is under the blue flowerpot.\n\nHere is a long document:\n{body}\n\nEnd of the document. Where is the key to the boathouse? Answer in one sentence."); e.prefill(p[:-8]); y = [e.check([t])[0].copy() if e.commit(0) is None else 0 for t in ()]; Y = []
for q in p[-8:]: Y.append(e.forward([q], raw=True).copy())
last = int(Y[-1].argmax()); out = [last]
while len(out) < 26 and last != c.t["content_model_end_sampling"]: last = int(e.forward([last], raw=True).argmax()); out.append(last)
np.save(f"cache/long_{k}_{n}.npy", np.stack(Y)); print(k, len(p), "tokens", f"{time.time()-t:.0f}s", repr(c.T.decode(out)))
