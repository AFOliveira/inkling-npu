"""Draft inputs captured by the engine against the CPU reference, in chunk mode and token by token."""
import sys, numpy as np; sys.path.insert(0, "src"); from runtime import Engine, TAPS
z = np.load("cache/trace.npz"); ids = z["ids"].tolist(); e = Engine("models/i4cw"); e.forward(ids[:60]); f = [e.feat.copy()]
for t in ids[60:90]: e.forward([t]); f.append(e.feat.copy())
f = np.concatenate(f)
for v, i in TAPS.items():
    r = z[f"{v}.h"][:90]; er = lambda a, b: round(float(np.linalg.norm(f[a:b, i] - r[a:b]) / np.linalg.norm(r[a:b])), 4); print(f"visit {v}: relative error, chunk {er(0, 60)}  single tokens {er(60, 90)}  (other visits for scale: {round(float(np.linalg.norm(z[f'{v+1}.h'][:90] - r) / np.linalg.norm(r)), 3)})")
