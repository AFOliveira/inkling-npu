"""Compare the attention graph with the reference trace, one layer visit at a time. usage: check_attn.py DEVICE visits..."""
import json, sys, time, numpy as np, openvino as ov; sys.path.insert(0, "src"); import graphs as G
dev, visits = sys.argv[1], list(map(int, sys.argv[2:])); tr = np.load("cache/trace.npz"); idx = json.load(open("models/i4cw/rest.json")); mm = np.memmap("models/i4cw/rest.bin", np.uint8, "r")
def W(k): o, d, s = idx[k]; n = int(np.prod(s)) * np.dtype(d).itemsize; return np.array(mm[o:o + n]).view(d).reshape(s)
core = ov.Core(); P, T, t0 = 1023, 1, 200; cms = {}; f16 = np.float16
def past(a, n, w): z = np.zeros((n, w), np.float32); m = min(n, len(a)); z[n - m:] = a[len(a) - m:]; return z
for v in visits:
    l = int(tr[f"{v}.layer"]); full, loop = l % 6 == 5, 18 <= v < 42; key = (full, loop); t = time.time()
    if key not in cms:
        cms[key] = core.compile_model(G.attention(T, P, *key), dev, {"PERFORMANCE_HINT": "LATENCY", **({"NPU_COMPILER_DYNAMIC_QUANTIZATION": "YES", "NPU_TURBO": "YES"} if dev == "NPU" else {})}).create_infer_request(); print(f"compiled {key} in {time.time()-t:.1f}s", flush=True)
    r = cms[key]; D = lambda k: tr[f"{v}.{k}"]; nb = D("blocks").shape[1]; bound = l % 6 == 0; o = slice(t0, t0 + 1); z = np.zeros((1, 2304))
    ins = {"h": D("h")[o], "keep": [[0. if bound else 1.]], "mask_attn": [[0. if i < nb or (i == 4 and l) or (i == 4) else -1e4 for i in range(5)]], "mask_mlp": [[0. if i < nb or i == 5 or (i == 4 and bound) else -1e4 for i in range(6)]]}
    for i in range(4): ins[f"blk{i}"] = D("blocks")[o, i] if i < nb else z + 1
    if loop: s0 = 18 + (v - 18) // 12 * 12; ins["bank0"], ins["bank1"] = tr[f"{s0-1}.blocks"][o, 2], tr[f"{s0-1}.out"][o]   # previous pass: its layer-12 block and its output
    kv = {c: D(c).transpose(1, 0, 2).reshape(-1, 1024) for c in "kv"}; ins["K"], ins["V"] = past(kv["k"][:t0], P, 1024), past(kv["v"][:t0], P, 1024)
    for c, k in (("k", "k_raw"), ("v", "v_raw"), ("a", "attn_out")): ins[c + "_st"] = D(k)[t0 - 3:t0]
    ins["mask"] = [[0. if j >= P - t0 else -1e4 for j in range(P + 1)]]; ins["bias"] = W(f"{l}.proj")[:, ::-1][None]
    for p in r.model_inputs:
        n = p.any_name; a = ins.get(n); a = W(f"{l}.{n}") if a is None else np.asarray(a); ten = r.get_tensor(n); ten.data[...] = a.reshape(ten.data.shape)
    r.infer(); ts = []
    for _ in range(20): t = time.perf_counter(); r.infer(); ts.append(time.perf_counter() - t)
    ref = {"k_new": kv["k"][o], "v_new": kv["v"][o], "k_raw": D("k_raw")[o], "a_raw": D("attn_out")[o], "x": D("mlp_in")[o], "router": D("router")[o]}
    err = {k: float(np.linalg.norm(r.get_tensor(k).data.astype(np.float64) - a) / np.linalg.norm(a)) for k, a in ref.items()}
    print(f"visit {v:2} layer {l:2} {'full ' if full else 'slide'} {'loop' if loop else '    '} {'bound' if bound else '     '} {np.median(ts)*1e3:5.2f}ms ", " ".join(f"{k}={e:.4f}" for k, e in err.items()), flush=True)
