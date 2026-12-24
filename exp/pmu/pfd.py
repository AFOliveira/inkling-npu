cl("#define F8(x) convert_float8(x)\n", open("exp/pmu/pf.txt").read()); opts("-DPFC=LSC_LDCC_L1UC_L3C")
cl("SG kernel void start(", '''// asks for small data the next kernels need while a big one keeps the memory busy anyway
SG kernel void fetch(global const float *HN, global const float *FB, global const half *HB, global const half *KC, global const half *VC, global const int *U, int4 blk, int4 cfg, int cap, int what) {
  int g = get_group_id(0), T = U[0], q = U[1] + T;
  if (what == 0) { if (g < 27) ahead((global const char *)FB + g * 8192, 8); else { int id[8] = {blk.x, blk.y, blk.z, blk.w, cfg.y, cfg.z, cfg.w, cfg.y}, j = g - 27; if (j < 7 && T <= 8) for (int t = 0; t < T; t++) ahead(HN + (id[j] * MT + t) * H, 9); } }
  else { if (g < 4) ahead(HB + RP + g * 4096, 8); else { int j = g - 4, h = j & 7, b = j >> 4; global const half *p = (j & 8 ? VC : KC) + (h * cap + b * 32) * 128; if (b * 32 < min(q, 256)) ahead(p, 8); } }
}
SG kernel void start(''')
g = F["gpu.py"]; a = "            c = add(\"pre\", (HN, FB,"; assert g.count(a) == 1
g = g.replace(a, "            fet = lambda what, n: add('fetch', (HN, FB, HB, KC, VC, U, blk, cfg, i(cap), i(what)), n * 16, 1, 16, par=1)\n            if v == 0: fet(0, 34)\n" + a)
a = "rows(AV, AS, X, Y, U,"; assert g.count(a) == 1; g = g.replace(a, "add('fetch', (HN, FB, HB, KC, VC, U, blk, cfg, i(cap), i(1)), 132 * 16, 1, 16); rows(AV, AS, X, Y, U,").replace("i(0)), R=8576)" if "i(0)), R=8576)" in g else "i(multi), i(0), R=8576)", "i(multi), i(0), R=8576, par=1)")
g = g.replace('rows = lambda *args, R: add("rows8", args, R // 4 * 16, 1, 16, 8)', 'rows = lambda *args, R, par=0: add("rows8", args, R // 4 * 16, 1, 16, 8, par)'); F["gpu.py"] = g
# the next visit's norms and states during `up`: the next layer's arguments are not known yet, so the command is added one visit later but placed here
