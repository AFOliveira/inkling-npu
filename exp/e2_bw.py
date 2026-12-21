"""Pure weight-streaming bandwidth of the NPU: one FC with W MB of constant i4/i8 weights, several token counts and shapes."""
import time, numpy as np, openvino as ov, openvino.opset15 as op
core = ov.Core(); rng = np.random.default_rng(0); K = []
def run(rows, cols, toks, ty, extra=None, conv=False):
    n = rows * cols // (2 if ty == "i4" else 1)
    b = rng.integers(0, 256, n, dtype=np.uint8); K.append(b)
    shp = (rows, cols, 1, 1) if conv else (rows, cols)
    w = op.constant(ov.Tensor(b, shp, ov.Type.i4 if ty == "i4" else ov.Type.i8))
    s = op.constant(np.full((rows,) + (1,) * (len(shp) - 1), 1e-3, np.float16))
    d = op.multiply(op.convert(w, ov.Type.f16), s)
    if conv:
        x = op.parameter((1, cols, 1, toks), ov.Type.f16); y = op.convolution(x, d, [1, 1], [0, 0], [0, 0], [1, 1])
    else:
        x = op.parameter((toks, cols), ov.Type.f16); y = op.matmul(x, d, False, True)
    cfg = {"PERFORMANCE_HINT": "LATENCY", "NPU_TURBO": "YES"}; cfg.update(extra or {})
    try:
        r = core.compile_model(ov.Model([y], [x]), "NPU", cfg).create_infer_request()
    except Exception as e: print("  fail", str(e)[-160:].replace("\n", " ")); return
    r.infer(); ts = []
    for _ in range(40): t = time.perf_counter(); r.infer(); ts.append(time.perf_counter() - t)
    ms = np.median(ts) * 1e3
    print(f"{ty} {rows}x{cols} toks={toks:3} {'conv' if conv else 'fc  '} {extra or ''} {ms:7.2f}ms {n/1e6:6.1f}MB {n/ms/1e6:6.1f} GB/s", flush=True)
run(512, 512, 1, "i4")
for t in (1, 4, 16, 64): run(18432, 2304, t, "i4")
run(18432, 2304, 4, "i8"); run(18432, 2304, 4, "i4", conv=True); run(2304, 18432, 4, "i4")
for p in ("optimization-level=2 performance-hint-override=latency", "optimization-level=3"):
    run(18432, 2304, 4, "i4", {"NPU_COMPILATION_MODE_PARAMS": p})
run(18432, 2304, 4, "i4", {"NPU_COMPILER_TYPE": "DRIVER"}); run(18432, 2304, 4, "i4", {"NPU_COMPILER_TYPE": "PLUGIN"})
