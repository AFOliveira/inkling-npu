import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, time, threading, numpy as np; sys.path.insert(0, "src"); from runtime import Engine, LIB, ptr
e = Engine("models/i4cw", draft=False); z = np.load("cache/gen.npz"); ids = z["code_ids"].tolist(); e.forward(ids[:41]); e.run(ids[41:49]); S = e.stage[8]; pc = time.perf_counter; i, w = ptr(S["ids"]), ptr(S["ws"])
x = np.zeros(1 << 14, np.float32)
def mhz(k=3000):                                                     # cycles of a dependent-add loop would be ideal; use the kernel's figure for this CPU
    c = os.sched_getcpu() if hasattr(os, "sched_getcpu") else 0; return open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read().strip()[:-3]
def med(f, before=None, k=50):
    t = []
    for _ in range(k):
        if before: before()
        s = pc(); f(); t.append(pc() - s)
    return f"{np.median(t)*1e3:.2f}"
flush = np.zeros(6_000_000, np.float32); cold = lambda: flush.sum(); V = S["v"][20]["V"]; npu = lambda: S["v"][20]["reqs"][511].infer()
for n in (1, 8):
    prep, pre, route = (lambda: LIB.prep(V, 0, 3, n)), (lambda: LIB.pre_attn_few(V, n)), (lambda: LIB.route_few(V, n, i, w))
    print(f"n={n} hot loop: prep {med(prep)}  pre incl. prep {med(pre)}  pre after prep {med(pre, prep)} | caches flushed: pre incl. prep {med(pre, cold)}  pre after prep {med(pre, lambda: (cold(), prep()))} | after an NPU call: pre after prep {med(pre, lambda: (npu(), prep()))}  prep during NPU call then pre {med(pre, lambda: (S['v'][20]['reqs'][511].start_async(), prep(), S['v'][20]['reqs'][511].wait()))}  MHz {mhz()}", flush=True)
