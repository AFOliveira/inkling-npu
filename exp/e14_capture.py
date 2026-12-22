"""Greedy generations with the draft model's inputs and the routed experts of every token."""
import sys, time, numpy as np; sys.path.insert(0, "src"); import chat; from runtime import Engine
P = {"pt": "Explica em português de Portugal o que é uma NPU e para que serve num portátil.", "code": "Write a Python function that parses a CSV line with quoted fields, without using the csv module. Add a short docstring.", "chat": "I have eggs, rice, spinach and soy sauce. Suggest a quick dinner and tell me how to make it."}
e = Engine("models/i4cw"); c = chat.Chat(e, temp=0); out = {}; t = time.time()
for k, q in P.items():
    e.reset(); ids = c.prompt(q); fresh = ids; F = []; lg = None
    c.fresh = True
    for i in range(0, len(ids), 128): lg = e.forward(ids[i:i + 128], True) ; F.append(e.feat.copy())
    e.trace = []; toks = list(ids)
    for n in range(75):
        tok = int(lg.argmax()); toks.append(tok)
        if tok in (200006, c.t["content_model_end_sampling"]): break
        lg = e.forward([tok]); F.append(e.feat.copy())
    out[k + "_ids"], out[k + "_np"], out[k + "_feat"], out[k + "_exp"] = np.array(toks), len(ids), np.concatenate(F).astype(np.float32), np.array(e.trace).reshape(-1, 48, 8); e.trace = None
    print(k, len(ids), len(toks) - len(ids), repr(c.T.decode(toks[len(ids):]))[:200], flush=True)
np.savez("cache/gen.npz", **out); print(f"{time.time()-t:.0f}s")
