# reading speed by message size, from memory in 2 MB pages (attention) and 4 KB pages (experts), past the GPU cache
L = base.L; L.g_program(open("exp/pmu/m18_msg.cl").read().encode(), b"-cl-std=CL3.0", b"exp/pmu/out/m18.bin") >= 0 or print(L.g_msg()); Y = L.g_alloc(4096, 0)
A = [base.AW[i] for i in range(8)]; E = [base.EW[i] for i in (0, 1, 2, 3, 20, 21, 22, 23)]; V = [L.g_view(p, 26836992, 1) for p in A], [L.g_view(p, 128 * 3981312, 1) for p in E]
def add(n, kind, p, th, kb): v = np.array([p, Y, kb], np.uint64); r = L.g_add(n, (kind + "pi").encode(), v.ctypes.data, th * 16, 1, 16, 1, 0, 1, 64); assert r >= 0, L.g_msg(); return r
for n in (b"m128", b"m256", b"m512", b"u512", b"m1024"):
    o = []
    for kb in (4, 8, 16):
        for W in V:
            k = [add(n, "m", p, 24576 // kb, kb) for p in W]; t = []
            for _ in range(6): L.g_run(k[0], k[-1] + 1, 1, 1); sp = L.g_spans(); t += [(sp[2 * c + 1] - sp[2 * c]) for c in k]
            o.append(f"{24576*1024/np.median(t):5.1f}")
    print(f"{n.decode():6s} GB/s, attention | experts:  " + "   ".join(f"{kb} KB per thread {a} | {b}" for kb, a, b in zip((4, 8, 16), o[::2], o[1::2])))
