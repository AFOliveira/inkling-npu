# models/i4cw/attn4b.bin: per layer rows q g r k (as in attn4.bin) and v, then the output rows; then the output layer. args: parts to take from gptq.py's results
import sys, json, numpy as np; sys.path.insert(0, "src"); import runtime as R; from runtime import ptr
H, NV = 2304, 200058; P = "models/i4cw/"; idx = json.load(open(P + "rest.json")); raw = np.memmap(P + "rest.bin", np.uint8, "r"); AV = 1888 * 4992
def get(k): o, d, sh = idx[k]; n = int(np.prod(sh)); return np.asarray(raw[o:o + n * np.dtype(d).itemsize].view(d)).reshape(sh)
def pack(q, s, sc, cols): q = np.ascontiguousarray(q); s = np.ascontiguousarray(s, np.float32); sc = np.ascontiguousarray(sc, np.float32); per = 2 * cols + cols // 12 * 2; o = np.empty(len(q) // 4 * per, np.uint8); R.LIB.int4_pack(ptr(q), ptr(s), ptr(sc), len(q), cols, ptr(o)); return o
z = {p: np.load(f"exp/pmu/out/gptq_{p}.npz") for p in "vou"}; Q = {p: z[p]["q"] for p in z}; S = {p: z[p]["s"] for p in z}; old = np.memmap(P + "attn4.bin", np.uint8, "r")
with open(P + "attn4b.bin", "wb") as f:
    for l in range(24): f.write(old[l * AV:(l + 1) * AV].data); f.write(pack(Q["v"][l], S["v"][l], get(f"{l}.Wv.s")[:, 0].astype(np.float32) * 16, H).data); f.write(pack(Q["o"][l], S["o"][l], get(f"{l}.Wo.s")[:, 0].astype(np.float32), 3072).data)
    us = np.zeros(NV + 2, np.float32); us[:NV] = get("Wu.s")[:, 0] * 16.; q = np.zeros((NV + 2, H), np.int8); q[:NV] = Q["u"][0]; s = np.zeros((NV + 2, 48), np.float32); s[:NV] = S["u"][0]; f.write(pack(q, s, us, H).data)
print("written", f.name if hasattr(f, "name") else "")
