"""CPU reference: the official transformers Inkling2Loop text model in fp32, experts decoded lazily from the checkpoint.
quant(W, layer, which, expert) may replace an expert matrix, to measure what a weight format costs end to end."""
import ctypes, json, re, time, torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from safetensors import safe_open
from transformers.models.inkling2_loop import modeling_inkling2_loop as M
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
ROOT = __file__.rsplit("/", 2)[0]; SRC = ROOT + "/models/src/"
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]); B = torch.arange(256)
PAIR = torch.stack((E2M1[B & 15], E2M1[B >> 4]), -1)
LIB = ctypes.CDLL(ROOT + "/src/libquant.so")
f = safe_open(SRC + "model-00001-of-00001.safetensors", "pt")
class Store:
    """Decoded expert matrices: up [2304 (gate|up), 2304], down [2304, 1152], fp32."""
    def __init__(s): s.t = {}
    def layer(s, l):
        if l not in s.t: s.t[l] = {k: f.get_tensor(f"model.llm.layers.{l}.mlp.experts.{k}") for k in
            [n.split("experts.")[1] for n in KEYS if n.startswith(f"model.llm.layers.{l}.mlp.experts.")]}
        return s.t[l]
    def get(s, l, which, e, slow=False):
        t = s.layer(l); w, sc = t[which + "_weight"][e], t[which + "_weight_scale"][e]; nv = which + "_weight_amax" in t
        fac = float(t[which + "_weight_amax"][e] / t[which + "_weight_outer_scale_denominator"][0]) if nv else 1.
        if slow: v = (PAIR[w.int()].reshape(*sc.shape, 16) * sc.float()[..., None] * fac if nv else w.float().reshape(*sc.shape, 32) * torch.exp2(sc.float() - 127)[..., None])
        else:
            v = torch.empty(w.shape[0], w.shape[1] * (2 if nv else 1)); P = lambda x: ctypes.c_void_p(x.data_ptr()); R_, C_ = map(ctypes.c_long, v.shape)
            LIB.nvfp4_decode(P(w), P(sc), ctypes.c_float(fac), R_, C_, P(v)) if nv else LIB.mxfp8_decode(P(w), P(sc), R_, C_, P(v))
        v = v.reshape(w.shape[0], -1)
        return torch.cat([v[0::2], v[1::2]]) if which == "w13" else v
def fit(W, group, w=None, qmax=7, steps=24):
    """fake-quantize W (symmetric, one scale per row or per `group` inputs)."""
    r, c = W.shape; W = W.contiguous(); o = torch.empty_like(W); s = torch.empty(r * (c // (group or c))); P = lambda x: ctypes.c_void_p(x.data_ptr() if x is not None else None)
    LIB.fit_sym(P(W), ctypes.c_long(r), ctypes.c_long(c), ctypes.c_long(group or c), P(w), qmax, steps, None, P(s), P(o)); return o
KEYS = list(f.keys()); STORE = Store(); POOL = ThreadPoolExecutor(14, initializer=lambda: torch.set_num_threads(1))
RULES = [(r"^model\.llm\.", ""), (r"^embed\.weight", "embed_tokens.weight"), (r"^embed_norm\.", "embed_tokens.embed_norm."),
 (r"mlp\.gate\.bias", "mlp.gate.e_score_correction_bias"), (r"controllers\.attn\.", "q_message_gate."), (r"controllers\.(k|v|mlp)\.", r"\1_message_gate."),
 (r"_gate\.down_weight", "_gate.down_proj.weight"), (r"_gate\.gain_weight", "_gate.message_gate_proj.weight"), (r"_gate\.forget_weight", "_gate.forget_gate_proj.weight"),
 (r"\.attn\.", ".self_attn."), (r"wq_du", "q_proj.linear"), (r"w(k|v)_dv", r"\1_proj.linear"), (r"self_attn\.(k|v)_sconv\.", r"self_attn.\1_proj.sconv."),
 (r"rel_logits_proj\.", "relative_position_bias."), (r"wr_du", "relative_position_bias.linear"), (r"q_l2_clip\.", "q_proj.norm."), (r"rel_l2_clip\.", "relative_position_bias.norm."),
 (r"wo_ud", "o_proj.linear"), (r"gate_attn", "o_proj.gate_proj"), (r"attn_sink_proj", "sink_proj"), (r"attn_sconv\.", "post_attention_convolution."), (r"mlp_sconv\.", "post_mlp_convolution."),
 (r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight"), (r"(convolution|sconv)\.static_w", r"\1.static_weight"), (r"(convolution|sconv)\.weight_proj", r"\1.weight_proj.weight"),
 (r"mlp_norm", "post_attention_layernorm"), (r"attn_norm", "input_layernorm"), (r"(q|k|v)_input_norm", r"\1_input_layernorm"),
 (r"attn_res\.mlp_queries\.(\d+)", r"layers.\1.mlp_input.query"), (r"attn_res\.output_query", "final_input.query")]
def load():
    cfg = Inkling2LoopTextConfig(**json.load(open(SRC + "config.json"))["text_config"]); cfg._attn_implementation = "eager"
    with torch.device("meta"): m = M.Inkling2LoopTextModel(cfg)
    sd = {}
    for k in KEYS:
        if not k.startswith("model.llm.") or ".experts." in k or "unembed" in k or "middle_cycle" in k: continue
        n = k
        for a, b in RULES: n = re.sub(a, b, n)
        n = re.sub(r"attn_res\.attn_queries\.(\d+)", lambda x: f"layers.{int(x[1])+1}.attention_input.query", n)
        sd[n] = f.get_tensor(k).float()
    q, kv = (f.get_tensor("model.llm.middle_cycle_cross_pass_" + n).float().unflatten(0, (-1, 2)) for n in ("queries", "kv_queries"))
    sd["message_input.query"] = torch.cat([q[:, :1], kv, q[:, 1:]], 1)
    r = m.load_state_dict(sd, strict=False, assign=True)
    assert not r.unexpected_keys, r.unexpected_keys[:5]
    assert all(".experts." in k for k in r.missing_keys), [k for k in r.missing_keys if ".experts." not in k][:5]
    left = [n for n, p in list(m.named_parameters()) + list(m.named_buffers()) if p.is_meta and ".experts." not in n]; assert not left, left[:5]
    head = f.get_tensor("model.llm.unembed.weight")[:cfg.unpadded_vocab_size].float()
    for i, l in enumerate(m.layers): l.mlp.experts.layer = i
    M.Inkling2LoopExperts.forward = experts_forward
    return m.eval(), head, cfg
QUANT, HOOK = None, None   # QUANT(layer, which) -> None | (group (0 = whole row), qmax, steps, importance or None)
def mul(l, which, e, x):
    t = STORE.layer(l); w, sc = t[which + "_weight"][e], t[which + "_weight_scale"][e]; nv = which + "_weight_amax" in t
    fac = float(t[which + "_weight_amax"][e] / t[which + "_weight_outer_scale_denominator"][0]) if nv else 1.
    rows, cols = w.shape[0], w.shape[1] * (2 if nv else 1); x = x.contiguous(); y = torch.empty(x.shape[0], rows)
    P = lambda v: ctypes.c_void_p(v.data_ptr() if v is not None else None); L = ctypes.c_long; q = QUANT(l, which) if QUANT else None
    g, qm, st, iw = q or (0, 7, 1, None); iw = iw[e].contiguous() if iw is not None else None
    LIB.expert_mul(int(nv), P(w), P(sc), ctypes.c_float(fac), L(rows), L(cols), P(x), L(x.shape[0]), P(y), int(q is not None), L(g or cols), P(iw), qm, st)
    return y
class Converted:
    """Weights as written by src/convert_experts.py, i.e. exactly what the NPU loads."""
    def __init__(s, d):
        import numpy as np
        s.j = json.load(open(d + "/experts.json")); s.b = np.memmap(d + "/experts.bin", np.uint8, "r"); z = np.load(d + "/scales.npz"); s.s = {"w13": z["up"], "w2": z["down"]}
    def mul(s, l, which, e, x):
        L = s.j["layers"][l]; up = which == "w13"; g = s.j["group_up" if up else "group_down"]; rows, cols = 2304, 2304 if up else 1152
        a = s.b.ctypes.data + L["offset"] + e * (L["up"] + L["down"]) + (0 if up else L["up"]); x = x.contiguous(); y = torch.empty(x.shape[0], rows); C = ctypes.c_long; V = ctypes.c_void_p
        LIB.conv_mul(V(a), V(s.s[which][l, e].ctypes.data), L["bits"], C(rows), C(cols), C(g), V(x.data_ptr()), C(x.shape[0]), V(y.data_ptr())); return y
CONV = None
def experts_forward(self, x, idx, w):
    l = self.layer; STORE.layer(l); out = torch.zeros_like(x); nt = torch.get_num_threads(); torch.set_num_threads(1)
    def one(e):
        t, p = torch.where(idx == e); h = x[t]; z = CONV.mul(l, "w13", e, h) if CONV else mul(l, "w13", e, h); g, u = (z[:, :1152], z[:, 1152:]) if CONV else (z[:, 0::2], z[:, 1::2])
        a = torch.tanh(g / 4) * 4 * torch.sigmoid(g) * torch.tanh(u / 25) * 25
        if HOOK: HOOK(l, e, h, a)
        return t, (CONV.mul(l, "w2", e, a) if CONV else mul(l, "w2", e, a)) * w[t, p, None]
    for t, y in POOL.map(one, idx.unique().tolist()): out.index_add_(0, t, y)
    torch.set_num_threads(nt); return out
def logits(m, head, ids):
    with torch.no_grad(): h = m(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0]
    return torch.tanh(h @ head.T / 30) * 30
