"""Counters of one kernel split by what goes on: little memory traffic (arithmetic), a lot (memory), in between. The raw counters are in every set: 36 memory reads, 10 em, 0 clocks.
python exp/pmu/p1_phase.py FILE KERNEL"""
import os, sys, pickle; os.environ["OPENBLAS_NUM_THREADS"] = "1"; import numpy as np
D = pickle.load(open(sys.argv[1], "rb")); name = sys.argv[2]; P = ["<10", "10-40", "40-70", ">70"]; E = [0, 10, 40, 70, 1e9]; R = {}; W = []
for st, x in D.items():
    k = [c[0] for c in x["k"]]; t, d, v = x["t"], x["d"], x["v"].astype(float); mem = v[:, k.index("raw36")] * 32 / d; ok = (d > 13000) & (d < 14000) & (x["why"] == 1); ph = np.full(len(t), -1)
    for y in x["K"]:
        for a, b, n in y:
            if n == name: m = (t - d > a + 1e5) & (t < b + 1e5); ph[m] = np.searchsorted(E, mem[m], "right") - 1
    ph[~ok] = -1; w = [(ph == i).sum() for i in range(4)]; W.append(np.array(w) / max(1, sum(w)))
    for j, n in enumerate(k): u = x["k"][j]; R[n if not n.startswith("raw") else f"{n}"] = [v[ph == i, j].sum() / max(1, d[ph == i].sum()) for i in range(4)] + [v[ph >= 0, j].sum() / d[ph >= 0].sum()]
print(f"{name}: share of time by memory traffic " + "  ".join(f"{p} GB/s {q*100:.0f}%" for p, q in zip(P, np.mean(W, 0))))
T = lambda *p: [sum(R[n][i] for n in R if all(q in n for q in p)) for i in range(5)]; M = lambda *p: [np.mean([R[n][i] for n in R if all(q in n for q in p)]) * 100 for i in range(5)]
for n, r in (("memory GB/s", R["GtiReadThroughput"]), ("engines active %", M("XveActive")), ("em %", M("EmActive")), ("fpu %", M("FpuActive")), ("send %", M("SendActive")), ("L3 GB/s", [64 * q for q in T("L3_READ_L3BANK")]), ("  hits GB/s", [64 * q for q in T("L3_HIT_L3BANK")]), ("L1 GB/s", [128 * q for q in T("LOAD_STORE_CACHE_ACCESS")]), ("  hits GB/s", [128 * q for q in T("LOAD_STORE_CACHE_HIT")]),
    ("L1->L3 reads GB/s", [128 * q for q in T("LOAD_STORE_CACHE_L3_READ")]), ("wait: message %", M("XVE_STALL_SBID")), ("wait: arithmetic %", M("XVE_STALL_ALUWR")), ("wait: other %", M("XVE_STALL_OTHER")), ("wait: control %", M("XVE_STALL_CONTROL")), ("wait: code %", M("XVE_STALL_INSTFETCH")), ("load unit full %", M("XVE_SHARED_FUNCTION")), ("pipe %", M("PIPESTALL")), ("memory queue full %", M("REQUEST_QUEUE_FULL")), ("L3 stall %", M("L3_STALL")), ("L3 busy %", M("L3_BUSY")), ("L3 superq %", M("SUPERQ")), ("alu0 %", M("ALU0_ALL_UTIL")), ("alu1 %", M("ALU1_ALL_UTIL")), ("int32 %", M("INT32_UTIL")), ("int16 %", M("INT16_UTIL")), ("math %", M("MATH_UTIL")), ("fp32 %", M("FP32_UTIL")), ("MHz", [q * 1e3 for q in R["GpuCoreClocks"]])):
    print(f"{n:22s}" + "".join(f"{q:9.1f}" for q in r))
