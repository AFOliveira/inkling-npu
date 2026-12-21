"""Everything except experts: attention + head matrices to INT8 (one scale per row), the rest to fp16. One page-aligned file + JSON index."""
import ctypes, json, os, re, sys, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out = sys.argv[1]; H = 2304; NV = 200058
S = ROOT + "/models/src/model-00001-of-00001.safetensors"; mm = np.memmap(S, np.uint8, "r"); n = int(mm[:8].view("<u8")[0]); hdr = json.loads(bytes(mm[8:8 + n]))
def T(k):
    h = hdr["model.llm." + k]; a, b = h["data_offsets"]; r = np.frombuffer(mm[8 + n + a:8 + n + b].tobytes(), {"BF16": "<u2", "F32": "<f4"}[h["dtype"]])
    if h["dtype"] == "BF16": r = (r.astype(np.uint32) << 16).view(np.float32)
    return r.reshape(h["shape"])
idx, blobs, off = {}, [], 0
def put(k, a):
    global off; a = np.ascontiguousarray(a); idx[k] = [off, str(a.dtype), list(a.shape)]; blobs.append(a); off += -(-a.nbytes // 4096) * 4096
def q8(k, w):   # row-wise INT8: pick the clip that minimises squared error
    m = np.abs(w).max(1, keepdims=True); m[m == 0] = 1; best = None
    for c in (1, .95, .9, .85, .8):
        s = m * c / 127; q = np.clip(np.rint(w / s), -128, 127); e = ((q * s - w) ** 2).sum(1, keepdims=True)
        if best is None: best, Q, SC = e, q.astype(np.int8), s
        else: b = e < best; best = np.where(b, e, best); Q = np.where(b, q.astype(np.int8), Q); SC = np.where(b, s, SC)
    return k, Q, SC.astype(np.float16)
f = lambda k, a: put(k, a.astype(np.float16)); jobs = []; t = time.time()
for l in range(24):
    A, L = f"layers.{l}.attn.", f"layers.{l}."; full = L + "q_input_norm.weight" in [k[10:] for k in hdr if k.startswith("model.llm." + L)]
    jobs += [(f"{l}.{a}", A + b) for a, b in (("Wq", "wq_du.weight"), ("Wg", "gate_attn.weight"), ("Wo", "wo_ud.weight"), ("Wk", "wk_dv.weight"), ("Wv", "wv_dv.weight"), ("Wr", "wr_du.weight"))]
    f(f"{l}.sink", T(A + "attn_sink_proj.weight")); f(f"{l}.qs", T(A + "q_l2_clip.scale")); f(f"{l}.rs", T(A + "rel_l2_clip.scale")); f(f"{l}.proj", T(A + "rel_logits_proj.proj")); f(f"{l}.gate", T(L + "mlp.gate.weight"))
    put(f"{l}.gate_bias", T(L + "mlp.gate.bias")); f(f"{l}.mlp_norm", T(L + "mlp_norm.weight"))
    f(f"{l}.in_norm", np.stack([T(L + f"{c}_input_norm.weight") for c in "qkv"]) if full else T(L + "attn_norm.weight")[None])
    # convolution taps stored by lag: tap[0] weights the current token
    f(f"{l}.attn_conv", T(L + "attn_sconv.weight")[:, 0, ::-1].T); f(f"{l}.mlp_conv", T(L + "mlp_sconv.weight")[:, 0, ::-1].T)
    for c in "kv":
        if full: f(f"{l}.{c}_conv", T(A + f"{c}_sconv.static_w")); f(f"{l}.{c}_dyn", T(A + f"{c}_sconv.weight_proj"))
        else: f(f"{l}.{c}_conv", T(A + f"{c}_sconv.weight")[:, 0, ::-1].T)
    f(f"{l}.attn_q", T(f"attn_res.attn_queries.{l-1}").reshape(-1, H) if l else np.zeros((3 if full else 1, H), np.float32)); f(f"{l}.mlp_q", T(f"attn_res.mlp_queries.{l}")[None])
    if 6 <= l < 18:
        q, kv = T("middle_cycle_cross_pass_queries").reshape(12, 2, H)[l - 6], T("middle_cycle_cross_pass_kv_queries").reshape(12, 2, H)[l - 6]; f(f"{l}.msg_q", np.stack([q[0], kv[0], kv[1], q[1]]))
        for a, b in (("down", "down_weight"), ("forget", "forget_weight"), ("gain", "gain_weight")): f(f"{l}.{a}", np.stack([T(L + f"controllers.{c}.{b}") for c in ("attn", "k", "v", "mlp")]))
f("out_q", T("attn_res.output_query")[None]); f("out_norm", T("norm.weight")); e = T("embed.weight"); r = np.sqrt((e.astype(np.float64) ** 2).mean(1, keepdims=True) + 1e-6); put("emb", (e / r * T("embed_norm.weight")).astype(np.float16)); del e
shapes = {}
for k, Q, SC in ThreadPoolExecutor(4).map(lambda j: q8(j[0], T(j[1])), jobs): put(k, Q); put(k + ".s", SC)
U = T("unembed.weight")[:NV]; parts = list(ThreadPoolExecutor(4).map(lambda i: q8("", U[i:i + 25008]), range(0, NV, 25008))); put("Wu", np.concatenate([p[1] for p in parts])); put("Wu.s", np.concatenate([p[2] for p in parts]))
o = np.memmap(out + "/rest.bin", np.uint8, "w+", shape=(off,))
for (k, (p, _, _)), a in zip(idx.items(), blobs): o[p:p + a.nbytes] = np.frombuffer(a.data if a.flags.c_contiguous else a.tobytes(), np.uint8)
o.flush(); json.dump(idx, open(out + "/rest.json", "w")); print(f"rest.bin {off/1e9:.2f} GB, {len(idx)} tensors, {time.time()-t:.0f}s"); print({k: v[2] for k, v in idx.items() if k.startswith(("5.", "6."))})
