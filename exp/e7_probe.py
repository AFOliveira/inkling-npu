import sys, time, numpy as np; sys.path.insert(0, "src"); import runtime as R; from runtime import Engine, ptr, LIB
e = Engine("models/i4cw"); ids = np.load("cache/trace.npz")["ids"].tolist(); e.forward(ids[:40]); [e.forward([t]) for t in ids[40:44]]
D = e.stage[1]["v"][8]; x = D["x"]; rng = np.random.default_rng(0); pc = time.perf_counter
def med(f, setup=lambda: None, n=150):
    ts = []
    for _ in range(n): setup(); t = pc(); f(); ts.append(pc() - t)
    return f"{np.median(ts[20:])*1e3:.2f}ms (p10 {np.percentile(ts[20:],10)*1e3:.2f})"
bind = lambda ids: [e.bind(x, i, 8, int(k)) for i, k in enumerate(ids)]
print("experts, same binding        ", med(x.infer)); print("experts, 8 new experts       ", med(x.infer, lambda: bind(rng.choice(128, 8, False))))
print("experts, rebind same pointers", med(x.infer, lambda: bind(range(8)))); print("binding itself               ", med(lambda: bind(rng.choice(128, 8, False))))
print("same binding after 0.3ms idle", med(x.infer, lambda: time.sleep(.0003))); print("same binding, 0.3ms busy CPU ", med(x.infer, lambda: [0 for _ in iter(lambda a=[pc()]: pc() - a[0] < .0003, False)]))
a = D["reqs"][1023]; print("attention, back to back      ", med(a.infer))
o = e.stage[1]["v"][9]["reqs"][1023]
def alt(): a.infer(); x.infer()
print("attention+experts alternating", med(alt)); vs = e.stage[1]["v"]
def sweep():
    for D in vs[6:18]: D["reqs"][1023].infer()
print("12 different layers attention", med(sweep, n=40), "-> per layer /12")
def sweepx():
    for D in vs[6:18]: D["x"].infer()
print("12 different layers experts  ", med(sweepx, n=40), "-> per layer /12")
import openvino as ov
io = e.stage[1]["io"]; V = D["V"]; print("host pre_attn", med(lambda: LIB.pre_attn(V, 0, 1)), " loop layer", med(lambda: LIB.pre_attn(vs[20]["V"], 0, 1)), " route loop", med(lambda: LIB.route(vs[20]["V"], 0, 1, ptr(e.stage[1]["ids"]), ptr(e.stage[1]["ws"]))))
