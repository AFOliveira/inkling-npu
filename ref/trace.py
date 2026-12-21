"""Record every layer visit of the exact reference (fp32) for graph-by-graph checks, plus the fp16 range of each quantity."""
import sys, time, torch, numpy as np; sys.path.insert(0, "ref"); import refmodel as R; from text import IDS
torch.set_num_threads(4); m, head, cfg = R.load(); R.CONV = R.Converted("models/i4cw"); D, V, ST = {}, [-1], {}
def st(k, x): a = x.abs(); r = ST.setdefault(k, [0, 0]); r[0] = max(r[0], float(a.max())); r[1] = max(r[1], float(x.pow(2).mean(-1).max()))
def pre(mod, a, kw):
    V[0] += 1; v = V[0]; D[f"{v}.layer"] = mod.self_attn.layer_idx; D[f"{v}.h"], D[f"{v}.blocks"] = a[0][0], a[1][0]
    if len(a) > 2: D[f"{v}.msg"] = a[2][0]; st("message", a[2])
    st("hidden", a[0]); st("blocks", a[1]) if a[1].shape[-2] else None
def post(mod, a, kw, o): D[f"{V[0]}.out"] = o[0]
def rec(k): 
    def f(mod, a, o): o = o[0] if isinstance(o, tuple) else o; D[f"{V[0]}.{k}"] = o[0]; st(k, o)
    return f
def recin(k):
    def f(mod, a): D[f"{V[0]}.{k}"] = a[0][0]; st(k, a[0])
    return f
for l in m.layers:
    l.register_forward_pre_hook(pre, with_kwargs=True); l.register_forward_hook(post, with_kwargs=True); l.mlp.register_forward_pre_hook(recin("mlp_in")); l.mlp.register_forward_hook(rec("mlp_out"))
    l.mlp.gate.register_forward_hook(lambda mod, a, o: D.__setitem__(f"{V[0]}.router", o[0])); a = l.self_attn
    a.register_forward_hook(rec("attn_out")); a.q_proj.linear.register_forward_hook(rec("q_raw")); a.k_proj.linear.register_forward_hook(rec("k_raw")); a.v_proj.linear.register_forward_hook(rec("v_raw"))
    a.k_proj.register_forward_hook(rec("k")); a.v_proj.register_forward_hook(rec("v")); a.relative_position_bias.register_forward_hook(rec("bias")); a.sink_proj.register_forward_hook(rec("sink")); a.relative_position_bias.linear.register_forward_hook(rec("rel_raw"))
t = time.time(); lg = R.logits(m, head, IDS); print(f"{time.time()-t:.0f}s, visits {V[0]+1}, layers", [D[f'{v}.layer'] for v in range(V[0] + 1)])
D["logits"] = lg; D["ids"] = torch.tensor(IDS); D["emb"] = D["0.h"]
np.savez("cache/trace.npz", **{k: (v.numpy() if torch.is_tensor(v) else v) for k, v in D.items() if not k.endswith((".bias", "q_raw", "rel_raw"))})
print("min mean-square of hidden", min(float(D[f"{v}.h"].pow(2).mean(-1).min()) for v in range(48)), "msg", min(float(D[k].pow(2).mean(-1).min()) for k in D if k.endswith(".msg")))
for k, (a, b) in ST.items(): print(f"{k:10} max|x| {a:10.2f}   max mean-square {b:12.1f}")
