# the draft's chain on the CPU, part by part, in the real rhythm (right after waiting for the GPU)
import os, sys, time; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = ["src", "exp"]; import numpy as np, runtime as R; from runtime import H, NV, ptr; from gpu import GpuEngine; from tokenizers import Tokenizer
e = GpuEngine("models/i4cw", 1024, verbose=False); d = e.draft; q = Tokenizer.from_file("models/src/tokenizer.json").encode(open("cache/long.txt").read()[:3000]).ids; e.prefill(q[:64]); pc = time.perf_counter; T = {}
def tick(k): global t; n = pc(); T.setdefault(k, []).append((n - t) * 1e3); t = n
for r in range(30):
    e.check(q[64:72]); t = pc(); h, w = d.block(q[72]); hy = w(); tick("block and output layer")
    R.LIB.likely(ptr(hy) + hy.strides[0], hy.strides[0] // 2, ptr(d.w2b), NV, d.B - 1, d.K, ptr(d.cand), ptr(d.many)); tick("likely")
    a = h @ d.rnn[:, 512:512 + H].T; tick("states x rnn"); b = d.rnn[:, 512 + H:] @ d.ctx + d.rb; tick("context x rnn"); fixed = a + b; st = np.zeros(256, np.float32); prev = q[72]; ids, val = np.zeros(64, np.int32), np.zeros(64, np.float32)
    for i in range(1, 8):
        j = fixed[i] + d.rnn[:, :512] @ np.concatenate([st, d.w1[prev].astype(np.float32)]); g = 1 / (1 + np.exp(-j[:256])); st = (g * st + (1 - g) * np.tanh(j[256:512])).astype(np.float32); lat = np.ascontiguousarray(np.tanh(j[512:]), np.float32); tick(f"link: rnn")
        R.LIB.draft_likely(ptr(hy) + i * hy.strides[0], ptr(d.w2), ptr(d.w2s), ptr(d.w2b), ptr(d.w2n), ptr(lat), ptr(d.cand[i - 1]), int(d.many[i - 1]), 64, ptr(ids), ptr(val)); tick("link: logits"); v = np.tanh(val / 30) * 30; p = np.exp(v - v[0]); float(p[0] / p.sum()); prev = int(ids[0]); tick("link: rest")
print({k: f"{np.median(v):.2f}" + (" x7" if len(v) > 100 else "") for k, v in T.items()}, "ms"); print(d.rnn.dtype, d.rnn.flags.c_contiguous, d.w2.dtype, flush=True); os._exit(0)
