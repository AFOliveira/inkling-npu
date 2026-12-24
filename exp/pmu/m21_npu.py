# the draft's NPU graph alone: time for different context windows P and block sizes B
import os, sys, time; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = ["src", "exp"]; import numpy as np, openvino as ov, graphs as G
core = ov.Core(); core.set_property({"CACHE_DIR": ""}); z = np.load("models/i4cw/draft.npz"); pc = time.perf_counter
for P, B in ((1023, 8), (511, 8), (255, 8), (1023, 6), (1023, 4)):
    t = pc(); r = core.compile_model(G.draft(P, B), "NPU", {"PERFORMANCE_HINT": "LATENCY", "NPU_COMPILER_DYNAMIC_QUANTIZATION": "YES", "NPU_TURBO": "YES"}).create_infer_request(); c = pc() - t
    ts = []
    for i in range(60): t = pc(); r.infer(); ts.append((pc() - t) * 1e3)
    gap = []
    for i in range(12): time.sleep(.1); t = pc(); r.infer(); gap.append((pc() - t) * 1e3)
    print(f"P={P:4d} B={B}: back to back {np.median(ts[10:]):.2f} ms, after 100 ms pause {np.median(gap):.2f} ms (compiled in {c:.1f} s)", flush=True)
os._exit(0)
