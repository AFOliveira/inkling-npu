"""Checkpoint experts -> page-aligned INT4/INT8 file the NPU reads. usage: convert_experts.py OUT [group=0] [i8 layers, e.g. 20-23]"""
import ctypes, json, os, sys, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LIB = ctypes.CDLL(ROOT + "/src/libquant.so")
out, group = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
i8 = range(*(lambda a, b: (a, b + 1))(*map(int, sys.argv[3].split("-")))) if len(sys.argv) > 3 else ()
S = ROOT + "/models/src/model-00001-of-00001.safetensors"; mm = np.memmap(S, np.uint8, "r"); n = int(mm[:8].view("<u8")[0]); hdr = json.loads(bytes(mm[8:8 + n]))
def T(l, k): h = hdr[f"model.llm.layers.{l}.mlp.experts.{k}"]; a, b = h["data_offsets"]; return mm[8 + n + a:8 + n + b], h
os.makedirs(out, exist_ok=True); H, I, E, NL = 2304, 1152, 128, 24; W1, W2 = 2 * I * H, H * I; lay, off = [], 0
for l in range(NL): b = 8 if l in i8 else 4; lay.append({"offset": off, "bits": b, "up": W1 * b // 8, "down": W2 * b // 8}); off += E * (W1 + W2) * b // 8
with open(out + "/experts.bin", "wb") as f: f.truncate(off)
o = np.memmap(out + "/experts.bin", np.uint8, "r+"); g1, g2 = group or H, group or I
su, sd = np.zeros((NL, E, 2 * I, H // g1), np.float16), np.zeros((NL, E, H, I // g2), np.float16); V = lambda a: ctypes.c_void_p(a.ctypes.data)
def one(a):
    l, e = a; L = lay[l]; p = L["offset"] + e * (L["up"] + L["down"])
    for k, rows, cols, g, dst, sc, de in (("w13", 2 * I, H, g1, o[p:p + L["up"]], su[l, e], 1), ("w2", H, I, g2, o[p + L["up"]:p + L["up"] + L["down"]], sd[l, e], 0)):
        w, _ = T(l, k + "_weight"); s, _ = T(l, k + "_weight_scale"); nv = f"model.llm.layers.{l}.mlp.experts.{k}_weight_amax" in hdr
        w, s = w[e * (w.size // E):(e + 1) * (w.size // E)], s[e * (s.size // E):(e + 1) * (s.size // E)]
        fac = float(T(l, k + "_weight_amax")[0].view("<f4")[e] / T(l, k + "_weight_outer_scale_denominator")[0].view("<f4")[0]) if nv else 1.
        LIB.convert(int(nv), V(w), V(s), ctypes.c_float(fac), ctypes.c_long(rows), ctypes.c_long(cols), de, L["bits"], ctypes.c_long(g), None, V(dst), V(sc))
t = time.time(); list(ThreadPoolExecutor(14).map(one, [(l, e) for l in range(NL) for e in range(E)])); o.flush()
np.savez(out + "/scales.npz", up=su, down=sd); json.dump({"layers": lay, "group_up": g1, "group_down": g2}, open(out + "/experts.json", "w"))
print(f"{out}: {off/1e9:.2f} GB in {time.time()-t:.0f}s; scale range {su.min():.2e}..{su.max():.2e} / {sd.min():.2e}..{sd.max():.2e}")
