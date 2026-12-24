# what does a tiny kernel cost, piece by piece? each one 40 times in a row, median of start-to-end from the GPU's clock, and start-to-start
L = base.L; e = load("src"); SRC = open("src/gpu.cl").read() + r'''
SG kernel void t_empty(global float *A, global float *C, local float *S) {}
SG kernel void t_barrier(global float *A, global float *C, local float *S) { barrier(CLK_LOCAL_MEM_FENCE); if (A == 0) C[0] = get_local_id(0); }
SG kernel void t_barrier4(global float *A, global float *C, local float *S) { for (int i = 0; i < 4; i++) barrier(CLK_LOCAL_MEM_FENCE); if (A == 0) C[0] = get_local_id(0); }
SG kernel void t_write(global float *A, global float *C, local float *S) { WF8(C + get_global_id(0) / 16 * 128, (float8)1); }
SG kernel void t_read(global float *A, global float *C, local float *S) { float8 x = RF8(A + get_global_id(0) / 16 * 128); if (x.s0 == 12345.f) C[0] = 1; }
SG kernel void t_rw(global float *A, global float *C, local float *S) { WF8(C + get_global_id(0) / 16 * 128, RF8(A + get_global_id(0) / 16 * 128)); }
SG kernel void t_reduce(global float *A, global float *C, local float *S) { float x = get_global_id(0); for (int i = 0; i < 16; i++) x = sub_group_reduce_add(x) * .01f; if (x == 12345.f) C[0] = 1; }
SG kernel void t_wsum(global float *A, global float *C, local float *S) { float a[1] = {get_global_id(0)}; wsum(S, a, 1); if (a[0] == 12345.f) C[0] = 1; }
SG kernel void t_all(global float *A, global float *C, local float *S) { global float *p = A + get_global_id(0) / 16 * 128; float8 x = RF8(p); float a[1] = {sum8(x * x)}; wsum(S, a, 1); WF8(C + get_global_id(0) / 16 * 128, x * inv(a[0])); }
'''; e.ok(L.g_program(SRC.encode(), b"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=64 -DRR=128 -DFLOOR=8192", b"exp/pmu/out/m11.bin")); A, C = L.g_alloc(1 << 20, 0), L.g_alloc(1 << 20, 0); K = []
def add(name, gx, lx): v = np.array([A, C, 4 * 18 * 8], np.uint64); return e.ok(L.g_add(name.encode(), b"ppl", v.ctypes.data, gx, 1, lx, 1, 0, 1, 64))
shapes = ((16, 16), (288, 288), (2048, 16), (16384, 16))
for n in ("t_empty", "t_barrier", "t_barrier4", "t_write", "t_read", "t_rw", "t_reduce", "t_wsum", "t_all"):
    o = []
    for gx, lx in shapes:
        if n in ("t_wsum", "t_all", "t_barrier", "t_barrier4") and lx == 16: o.append("      -     "); continue
        k = [add(n, gx, lx) for _ in range(40)]; d, st = [], []
        for _ in range(6): L.g_run(k[0], k[-1] + 1, 1, 1); sp = L.g_spans(); d += [(sp[2 * c + 1] - sp[2 * c]) / 1e3 for c in k[4:]]; st += [(sp[2 * c + 2] - sp[2 * c]) / 1e3 for c in k[4:-1]]
        o.append(f"{np.median(d):5.1f} {np.median(st):5.1f} ")
    print(f"{n:11s}" + " | ".join(o))
print("columns: us running, us from start to start, for 1 thread | one group of 18 threads | 128 single threads | 1024 single threads")
