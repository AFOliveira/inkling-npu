"""A prompt whose last chunk needs the large window, then single tokens: they must see that chunk. Compared with feeding the tail one by one."""
import sys, numpy as np; sys.path.insert(0, "src"); from runtime import Engine
ids = np.load("cache/long.npz")["ids"].tolist(); e = Engine("models/i4cw"); ls = lambda x: x - np.logaddexp.reduce(x.astype(np.float64)); arr = lambda: [x if isinstance(x, np.ndarray) else x.data for st in e.st for x in st.values()]
[e.forward(ids[i:i + 128], False) for i in range(0, 896, 128)]; snap = [a.copy() for a in arr()]; end = 926
def branch(tail, old=False):
    e.n, e.big = 896, e.PS
    for a, b in zip(arr(), snap): a[:] = b
    for v in range(48):                                            # forget the tail in every cache, so a stale copy cannot hide a missing one
        for K, V in e.kv[v].values(): K.data[:, 896:end + 4] = 0; V.data[:, 896:end + 4] = 0
    tail()
    if old: e.big = None                                           # what the first version did: fall back to the small window
    r = [ls(e.forward([t])) for t in ids[end:end + 4]]; return r, e.big, all((np.abs(e.kv[v][e.big][0].data[:, 896:end].astype(np.float32)).sum(-1) > 0).all() for v in (5, 11, 23, 47))
ref, _, _ = branch(lambda: [e.forward([t], False) for t in ids[896:end]])
for name, old in (("old behaviour", True), ("fixed", False)):
    r, big, ok = branch(lambda: e.forward(ids[896:end], False), old); print(f"{name:14} window {big:4}  last chunk's keys present: {ok!s:5}  KL vs one by one", [round(float((np.exp(a) * (a - b)).sum()), 5) for a, b in zip(ref, r)], "top1", [bool(a.argmax() == b.argmax()) for a, b in zip(ref, r)])
