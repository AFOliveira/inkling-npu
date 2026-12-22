"""The checkpoint's draft model (mtp.safetensors): large matrices to INT4 (one scale per row), the output bias table to INT8. usage: convert_draft.py OUT"""
import ctypes, json, os, sys, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LIB = ctypes.CDLL(ROOT + "/src/libquant.so"); out = sys.argv[1]; NV = 200058; t = time.time(); L = ctypes.c_long; V = lambda a: ctypes.c_void_p(a.ctypes.data)
mm = np.memmap(ROOT + "/models/src/mtp.safetensors", np.uint8, "r"); n = int(mm[:8].view("<u8")[0]); hdr = json.loads(bytes(mm[8:8 + n])); idx = json.load(open(out + "/rest.json"))
def T(k): a, b = hdr[k]["data_offsets"]; return (np.frombuffer(mm[8 + n + a:8 + n + b].tobytes(), "<u2").astype(np.uint32) << 16).view(np.float32).reshape(hdr[k]["shape"])
def fit(w, qmax):
    w = np.ascontiguousarray(w, np.float32); q, s = np.zeros(w.shape, np.int8), np.zeros((len(w), 1), np.float32); LIB.fit_sym(V(w), L(w.shape[0]), L(w.shape[1]), L(w.shape[1]), None, qmax, 24 if qmax == 7 else 8, V(q), V(s), None); return q, s
D = {}; f16 = np.float16
for l in range(3):
    p = f"layers.{l}."
    for a, b in dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj", kc="self_attn.k_proj_ctx", vc="self_attn.v_proj_ctx", gt="mlp.gate_proj", up="mlp.up_proj", dn="mlp.down_proj").items():
        q, s = fit(T(p + b + ".weight"), 7); q = q.reshape(-1, 2) & 15; D[f"{l}.{a}"] = (q[:, 0] | q[:, 1] << 4).astype(np.uint8); D[f"{l}.{a}.s"] = s.astype(f16)
    for a, b in dict(n1="input_layernorm", n2="post_attention_layernorm", qn="self_attn.q_norm", kn="self_attn.k_norm", knc="self_attn.k_norm_ctx").items(): D[f"{l}.{a}"] = T(p + b + ".weight")[None].astype(f16)
a = np.exp(T("fuse_weight").astype(np.float64)); D["mix"] = (a / a.sum(1, keepdims=True)).astype(np.float32); D["ctx_norm"] = np.stack([T(f"layers.{l}.dflare_norm.weight") for l in range(3)] + [T("markov_head.dflare_norm.weight")])
D["norm"] = T("norm.weight")[None].astype(f16); D["mask"] = T("mask_embed"); D["w1"] = T("markov_head.markov_w1.weight")[:NV].astype(f16); D["rnn"], D["rnn_b"] = T("markov_head.rnn_proj.weight"), T("markov_head.rnn_proj.bias")
# bias table = output head x hidden_out, one row per vocabulary entry
rd = lambda k, t: np.fromfile(out + "/rest.bin", t, int(np.prod(idx[k][2])), offset=idx[k][0]).reshape(idx[k][2]); Q, S = rd("Wu", np.int8), rd("Wu.s", f16).astype(np.float32).reshape(-1, 1); hw, hb = T("markov_head.hidden_out.weight"), T("markov_head.hidden_out.bias")
W = np.concatenate([(Q[i:i + 8192].astype(np.float32) * S[i:i + 8192]) @ np.c_[hw, hb] for i in range(0, NV, 8192)]); q, s = fit(W[:, :256], 127); D["w2"], D["w2_s"], D["w2_b"], D["w2_sum"] = q, s[:, 0], W[:, 256].copy(), q.sum(1, dtype=np.int32)
np.savez(out + "/draft.npz", **D); print(f"draft.npz {os.path.getsize(out + '/draft.npz')/1e6:.0f} MB in {time.time()-t:.0f}s")
