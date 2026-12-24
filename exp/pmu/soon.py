# while small kernels run: weights of the next matrices into the GPU cache. KB per companion: Q qkv, A attn, R route, D gate_down, U gate_up, O router, P pick; pre: E, first gates: D1, U1
cl("SG kernel void start(", '''// companion of a small kernel: reads a stretch of the weights that come next into the GPU cache, `each` KB per thread. The memory would have nothing to do meanwhile
SG kernel void soon(global const uchar *W, int from, int each, global int *no) {
  global const uint *p = (global const uint *)(W + (from + (int)get_group_id(0) * each) * 1024); uint z = 0; LOOP for (int i = 0; i < each; i++, p += 256) { uint8 a = intel_sub_group_block_read8(p), b = intel_sub_group_block_read8(p + 128); a ^= b; a.lo ^= a.hi; a.lo.lo ^= a.lo.hi; z ^= a.s0 ^ a.s1; }
  if (z == 0x12345678 && from < 0) no[0] = 1;
}
SG kernel void start(''')
F["gpu.cl"] = F["gpu.cl"].replace("global const int *U, int multi\n", "global const int *U, int multi, int g0\n").replace("#define ONE int g = get_group_id(0), t = 0; IN4", "#define ONE int g = get_group_id(0) + g0, t = 0; IN4")
cl("SG kernel void out4_##N(global const uchar *W0, global const half *X, global float *Y, global const int *U) { int g = get_group_id(0), t = 0;", "SG kernel void out4_##N(global const uchar *W0, global const half *X, global float *Y, global const int *U, int g0) { int g = get_group_id(0) + g0, t = 0;")
KB = dict(dict(Q=640, A=1152, R=1024, D=1280, U=640, O=640, P=512, E=0, D1=0, U1=0, TH=128, LO=1, HI=8), **K); KB = {k: v for k, v in KB.items()}
py("    def build(s):\n", f"    KB = {KB!r}\n    def build(s):\n")
g = F["gpu.py"]
def r(a, b, n=1):
    global g
    assert g.count(a) == n, (a[:90], g.count(a)); g = g.replace(a, b)
r("            def gates(i0, n):\n                if loop: two(\"gate_down\", HV, HB, 4, (GX, GS, GZ, i(i0), i(n)), 64 * 16, n, 16); two(\"gate_up\", HV, HB, 4, (GX, GZ, i(i0), i(n)), 144 * 16, n, 16);",
  """            def soon(k):                                                      # beside the kernel just added. Which matrix: the attention output of this visit, or the rows of the next
                kb = s.KB[k]
                if not kb: return
                out = k in "QA"; u = v if out or k in ("E", "D1", "U1") else v + 1
                if u == 48: return
                at = ahead.setdefault((out, u), 0); add("soon", (s.AW[LAYERS[u]] + (AO if out else 0), i(at), i(kb // s.KB["TH"]), P), s.KB["TH"] * 16, 0, 16, 1, 1, s.KB["LO"], s.KB["HI"]); ahead[out, u] = at + kb
            def split(name, args, n, size, off, out, *shape, **k):            # what soon() has read comes from the cache, the rest past it
                f = ahead.get((out, v), 0) * 1024 // size
                if f: each(name, (s.AW[l], *args, i(0)), f * 16, *shape, most=8, lo_=s.KB["LO"], hi_=s.KB["HI"]); each(name, (AW, *args, i(f)), (n - f) * 16, *shape[:3], 1, most=8, lo_=s.KB["LO"], hi_=s.KB["HI"])
                each(name, (AW, *args, i(0)), n * 16, *shape, most=8, lo_=s.KB["HI"] + 1 if f else 1)
            def gates(i0, n):
                if loop: two("gate_down", HV, HB, 4, (GX, GS, GZ, i(i0), i(n)), 64 * 16, n, 16); soon("D" if i0 else "D1"); two("gate_up", HV, HB, 4, (GX, GZ, i(i0), i(n)), 144 * 16, n, 16); soon("U" if i0 else "U1");""")
r("def each(name, *a, most=MT):", "def each(name, *a, most=MT, lo_=1, hi_=8):"); r('(8, 7, 8)): add(f"{name}_{n}", *a, lo=lo, hi=hi)', '(8, 7, 8)):\n                if hi >= lo_ and lo <= hi_: add(f"{name}_{n}", *a, lo=max(lo, lo_), hi=min(hi, hi_))')
r('each("rows4", (AW, XI, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 1, most=8); s.L.g_use(s.big); add("rows4m", (AW, XI, Y, U, i(multi)),', 'split("rows4", (XI, Y, U, i(multi)), 2144, 4992, 0, False, 1, 16, 8, 1); s.L.g_use(s.big); add("rows4m", (AW, XI, Y, U, i(multi), i(0)),')
r('each("out4", (AW, O, AY, U), H // 4 * 16, 1, 16, 8)', 'split("out4", (O, AY, U), 576, 6656, AO, True, 1, 16, 8, 0); add("out4", (AW, O, AY, U), H // 4 * 16, 1, 16, 8, lo=9)')
r("        plan, bl = [], []", "        ahead = {}; plan, bl = [], []")
r('i(cap)), 64 * 16, 1, 16); [(s.L.g_use(p)', 'i(cap)), 64 * 16, 1, 16); soon("Q"); [(s.L.g_use(p)'); r("(s.big, \"attn8\", 8, 9, MT))]; s.L.g_use(s.main)", "(s.big, \"attn8\", 8, 9, MT))]; s.L.g_use(s.main); soon(\"A\")")
r('i(loop), loc(18 * 16)), wide, 1, wide); gates(3, 1)', 'i(loop), loc(18 * 16)), wide, 1, wide); soon("R"); gates(3, 1)'); r('two("router", HV, HB, 4, (X, RO), 128 * 16, 1, 16); add("pick", (RO, FB, ID, WT, P, U), 16, 1, 16);', 'two("router", HV, HB, 4, (X, RO), 128 * 16, 1, 16); soon("O"); add("pick", (RO, FB, ID, WT, P, U), 16, 1, 16); soon("P");')
F["gpu.py"] = g
