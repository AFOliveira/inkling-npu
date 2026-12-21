import sys, time, collections, numpy as np, openvino as ov; sys.path.insert(0, "src"); import graphs as G
core = ov.Core(); ctx = core.get_default_context("NPU")
def prof(name, m, top=16):
    cm = core.compile_model(m, "NPU", {"PERFORMANCE_HINT": "LATENCY", "NPU_COMPILER_DYNAMIC_QUANTIZATION": "YES", "NPU_TURBO": "YES", "PERF_COUNT": "YES"}); r = cm.create_infer_request()
    for p in r.model_inputs: t = ctx.create_host_tensor(p.element_type, p.shape); r.set_tensor(p.any_name, t); t.data[...] = 1 if p.element_type == ov.Type.f16 else 17
    for _ in range(5): r.infer()
    ts = []
    for _ in range(30): t = time.perf_counter(); r.infer(); ts.append(time.perf_counter() - t)
    P = r.get_profiling_info(); tot = sum(p.real_time.total_seconds() for p in P); print(f"\n== {name}: wall {np.median(ts)*1e3:.2f}ms (p10 {np.percentile(ts,10)*1e3:.2f}), {len(P)} ops, op time sum {tot*1e3:.2f}ms")
    for p in sorted(P, key=lambda p: -p.real_time)[:top]: print(f"  {p.real_time.total_seconds()*1e6:7.0f}us cpu {p.cpu_time.total_seconds()*1e6:6.0f} {p.exec_type:10} {p.node_type:16} {p.node_name[:80]}")
if __name__ == "__main__":
    prof("sliding loop P=1023", G.attention(1, 1023, False, True)); prof("full P=4095", G.attention(1, 4095, True, False), 12); prof("experts", G.experts(1), 12)
