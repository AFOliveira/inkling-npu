# what a hand-over costs: kernel to kernel with a barrier, kernel to kernel by waiting for a word in memory (no barrier), and between the phases of one kernel. us per stage, from chains of different length. args: [parts]
import ctypes; L = base.L; parts = args[0] if args else "abc"
SRC = r'''
#define SG __attribute__((intel_reqd_sub_group_size(16)))
#define LOOP __attribute__((opencl_unroll_hint(1)))
uint __builtin_IB_lsc_load_global_uint(const __global uint *p, int o, int c);
inline uint peek(global const uint *p) { uint v = 0; if (!get_sub_group_local_id()) v = __builtin_IB_lsc_load_global_uint(p, 0, 2); return sub_group_broadcast(v, 0); }
SG kernel void one(global uint *F, int k, int stamp, local uint *S) { if (!get_global_id(0)) F[k * 16] = stamp; }
SG kernel void grp(global uint *F, int k, int stamp, local uint *S) { S[get_local_id(0)] = k; barrier(CLK_LOCAL_MEM_FENCE); if (!get_global_id(0)) F[k * 16] = stamp + S[17] - k; }
// waits for the word of the stage before
SG kernel void wone(global uint *F, int k, int stamp, local uint *S) { LOOP for (int i = 0; i < 20000; i++) if (peek(F + k * 16 - 16) == stamp) break; if (!get_global_id(0)) F[k * 16] = stamp; }
// all threads of the group wait themselves, meet, one writes
SG kernel void wgrp(global uint *F, int k, int stamp, local uint *S) { LOOP for (int i = 0; i < 20000; i++) if (peek(F + k * 16 - 16) == stamp) break; S[get_local_id(0)] = k; barrier(CLK_LOCAL_MEM_FENCE); if (!get_global_id(0)) F[k * 16] = stamp + S[17] - k; }
// n stages in one kernel: groups meet at a counter in memory (one thread per group counts and looks), the threads of a group at a barrier
SG kernel void meet(global uint *F, int n, int stamp, local uint *S) {
  int G = get_num_groups(0); LOOP for (int k = 0; k < n; k++) { barrier(CLK_LOCAL_MEM_FENCE); if (!get_sub_group_id()) { if (!get_sub_group_local_id()) atomic_inc((global volatile int *)F + 2048); LOOP for (int i = 0; i < 20000; i++) if ((int)peek(F + 2048) >= (stamp * n + k + 1) * G) break; } barrier(CLK_LOCAL_MEM_FENCE); }
}
// the same without local memory: every thread counts and looks
SG kernel void meet1(global uint *F, int n, int stamp, local uint *S) {
  int G = get_num_groups(0); LOOP for (int k = 0; k < n; k++) { if (!get_sub_group_local_id()) atomic_inc((global volatile int *)F + 2048); LOOP for (int i = 0; i < 20000; i++) if ((int)peek(F + 2048) >= (stamp * n + k + 1) * G) break; }
}
// n stages inside one group only
SG kernel void slm(global uint *F, int n, int stamp, local uint *S) { LOOP for (int k = 0; k < n; k++) { S[get_local_id(0)] = k; barrier(CLK_LOCAL_MEM_FENCE); } if (S[0] == 12345) F[0] = 1; }
// one thread after another in a chain of loads from memory
SG kernel void hop(global uint *F, int n, int stamp, local uint *S) { uint a = 0; LOOP for (int k = 0; k < n; k++) a = peek(F + 4096 + (a & 1) + k * 16); if (a == 12345) F[0] = 1; }
SG kernel void atom(global uint *F, int n, int stamp, local uint *S) { int a = 0; LOOP for (int k = 0; k < n; k++) { int v = 0; if (!get_sub_group_local_id()) v = atomic_inc((global volatile int *)F + 3000 + (a & 1)); a = sub_group_broadcast(v, 0); } if (a == 12345678) F[0] = 1; }
'''
h = hashlib.sha1(SRC.encode()).hexdigest()[:8]; r = L.g_program(SRC.encode(), b"-cl-std=CL3.0 -cl-mad-enable", f"exp/pmu/out/p3_micro_{h}.bin".encode()); assert r >= 0, L.g_msg().decode()[:1500]
F = L.g_alloc(1 << 20, 0); c0 = L.g_count(); Z = np.zeros(1 << 18, np.uint32); stamp = [0]
def add(n, k, gx, lx, par): v = np.array([F, k, 0, 4 * 2048], np.uint64); c = L.g_add(n.encode(), b"piil", v.ctypes.data, gx, 1, lx, 1, par, 1, 64); assert c >= 0, L.g_msg(); return c
def run(c, prof=0):
    stamp[0] += 1
    for x in c: L.g_setarg(x, 2, ord("i"), stamp[0])
    L.g_run(c[0], c[-1] + 1, 1, prof)
try:
    if "a" in parts:
        for n, gx, lx, par, w in (("one", 16, 16, 0, "1 thread, barrier"), ("grp", 288, 288, 0, "18 threads in a group, barrier"), ("one", 144 * 16, 16, 0, "144 threads, barrier"), ("one", 16384, 16, 0, "1024 threads, barrier"), ("one", 16, 16, 1, "1 thread, nothing"), ("wone", 16, 16, 1, "1 thread, waits for the word before"), ("wgrp", 288, 288, 1, "18 threads in a group, wait for the word"), ("wone", 144 * 16, 16, 1, "144 threads, wait for the word")):
            c = [add(n, k, gx, lx, par) for k in range(1, 201)]; t = {40: [], 200: []}; L.g_copy(F, Z.ctypes.data, 1 << 14)
            for i in range(30):
                for m in t:
                    stamp[0] += 1; [L.g_setarg(x, 2, ord("i"), stamp[0]) for x in c]; L.g_copy(F, np.full(1, stamp[0], np.uint32).ctypes.data, 4); a = pc(); L.g_run(c[0], c[m - 1] + 1, 1, 0); t[m].append(pc() - a)
            sp = []
            for i in range(5): stamp[0] += 1; [L.g_setarg(x, 2, ord("i"), stamp[0]) for x in c]; L.g_copy(F, np.full(1, stamp[0], np.uint32).ctypes.data, 4); L.g_run(c[0], c[-1] + 1, 1, 1); s = L.g_spans(); sp += [((s[2 * x + 1] - s[2 * x]) / 1e3, (s[2 * x + 2] - s[2 * x + 1]) / 1e3) for x in c[60:-1]]
            m = np.median(sp, 0); print(f"{w:42s} {(np.min(t[200]) - np.min(t[40])) / 160 * 1e6:6.2f} us (median {(np.median(t[200]) - np.median(t[40])) / 160 * 1e6:.2f}); profiled {m[0]:.2f} running + {m[1]:.2f} pause", flush=True); L.g_drop(c[0], c[-1] + 1)
    if "b" in parts:
        for n, groups, th in (("meet", 8, 16), ("meet", 8, 64), ("meet", 4, 64), ("meet", 2, 64), ("meet", 16, 64), ("meet1", 8, 1), ("meet1", 64, 1), ("meet1", 144, 1), ("slm", 1, 18), ("slm", 1, 64), ("slm", 8, 64), ("hop", 1, 1), ("atom", 1, 1)):
            t = {}
            for K in (100, 1000):
                c = add(n, K, groups * th * 16, th * 16, 0); t[K] = []
                for i in range(12): L.g_copy(F, Z.ctypes.data, 1 << 14); L.g_setarg(c, 2, ord("i"), 0); L.g_run(c, c + 1, 1, 1); s = L.g_spans(); t[K].append((s[2 * c + 1] - s[2 * c]) / 1e3)
                L.g_drop(c, c + 1)
            print(f"{n:6s} {groups:3d} groups of {th:2d} threads: {(np.median(t[1000]) - np.median(t[100])) / 900:.3f} us per stage; kernel with 100: {np.median(t[100]):.1f} us  {rd('/sys/class/drm/card1/gt_act_freq_mhz')} MHz", flush=True)
finally: L.g_free(F)
