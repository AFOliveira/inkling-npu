# puts the results of the four tracks together in src/: D (growing caches), B (experts in one kernel), C (attention far back), A (smaller code, fewer flushes). Run once from the project folder, on b611e44
import subprocess, sys; run = lambda c, f=None: subprocess.run(c, shell=True, check=True, stdin=f and open(f))
run("git apply exp/pmu/d_best.patch"); run("python3 exp/pmu/c_long_gpu_c.py src/gpu.c"); s = open("src/gpu.c").read()
def r(a, b):
    global s; assert s.count(a) == 1, (a, s.count(a)); s = s.replace(a, b)
r("if (sent == 1 || sent == 8 || sent % 48 == 24) clFlush(Q);", "if (sent == 1 || sent == 8 || sent == 40 || sent == 240) clFlush(Q);")
r("static char names[128][32], msg[65536]; static int nn; static double ms[128];", "static char names[256][32], msg[65536]; static int nn; static double ms[256];")
r("if (j == nn) strncpy(names[nn++], name, 31);", 'if (j == 256) return fail("too many kernel names", 0); if (j == nn) strncpy(names[nn++], name, 31);')
open("src/gpu.c", "w").write(s)
c = open("exp/pmu/c_long_best.py").read(); i = c.index("if \"s.cache(cap), s.cache(cap)\" not in F[\"gpu.py\"]"); assert c[i:].count("\n") <= 1, c[i:]
c = c[:i] + '''py("s.cache(cap), s.cache(cap)", "s.cache(cap, host=not full), s.cache(cap, host=not full)")
i = F["gpu.py"].index("    def cache(s, cap, used=0):"); j = F["gpu.py"].index("    def free(s, p): s.L.g_free(p)")
F["gpu.py"] = F["gpu.py"][:i] + \'\'\'    def cache(s, cap, used=0, host=False):
        """keys or values of 8 heads for `cap` positions, set to zero (g_alloc does that for GPU-only memory): the driver hands out used memory as it is, and what happens to be a NaN there would spread"""
        a = s.buf((8, cap // 16, KVB), np.uint8, host)
        if host: a[:] = 0
        return a.ctypes.data if host else a
\'\'\' + F["gpu.py"][j:]
'''
open("exp/pmu/out/c_on_d.py", "w").write(c)
for f in ("exp/pmu/b_best.py", "exp/pmu/out/c_on_d.py", "exp/pmu/a_best.py"): run("python3 exp/pmu/mk.py merged", f); run("cp exp/pmu/v/merged/gpu.cl exp/pmu/v/merged/gpu.py src/"); print(f, "ok")
run("gcc -O2 -shared -fPIC -Idriver/root/usr/include -o src/libgpu.so src/gpu.c -l:libOpenCL.so.1")
