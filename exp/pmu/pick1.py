# router and pick in one kernel for up to TMAX tokens: one work-group of 64 threads per token, two rows each, the first thread picks
cl("// the 8 experts of each token and their weights\n", '''// both in one for few tokens: 64 threads with two rows each, then the first one picks
''' + "")
g = F["gpu.cl"]; a = g.index("SG kernel void pick("); b = g.index("\n}\n", a) + 3; old = g[a:b]
body = old.replace("SG kernel void pick(global const float *RO, global const float *FB,", "inline void choose(float8 p, int t, int l, global const float *FB,").replace("  int t = get_group_id(1), l = L;\n  float8 p = RF8(RO + t * 128);\n", "")
assert body != old
new = body + '''SG kernel void pick(global const float *RO, global const float *FB, global int *ID, global float *WT, global int *P, global const int *U) { int t = get_group_id(1); choose(RF8(RO + t * 128), t, L, FB, ID, WT, P, U); }
SG kernel void route_pick(global const half *HB, global const half *X, global const float *FB, global int *ID, global float *WT, global int *P, global const int *U, local float *S) {
  int r = get_sub_group_id() * 2, t = get_group_id(1); global const half *w = HB + ROUTER + r * H, *x = X + t * H; float a = 0, b = 0;
  LOOP for (int c = 0; c < H; c += 256) { half8 u = RH8(w + c), v = RH8(w + c + 128), o = RH8(w + H + c), q = RH8(w + H + c + 128); float8 y = F8(RH8(x + c)), z = F8(RH8(x + c + 128)); a += sum8(F8(u) * y) + sum8(F8(v) * z); b += sum8(F8(o) * y) + sum8(F8(q) * z); }
  a = sub_group_reduce_add(a) * XS; b = sub_group_reduce_add(b) * XS; if (!L) { S[r] = a; S[r + 1] = b; } barrier(CLK_LOCAL_MEM_FENCE); if (r) return;
  choose(as_float8(intel_sub_group_block_read8((local const uint *)S)), t, L, FB, ID, WT, P, U);
}
'''
F["gpu.cl"] = g[:a] + new + g[b:]
py('two("router", HV, HB, 4, (X, RO), 128 * 16, 1, 16); add("pick", (RO, FB, ID, WT, P, U), 16, 1, 16);', f'''add("route_pick", (HV, X, FB, ID, WT, P, U, loc(128)), 1024, 1, 1024, hi={TMAX}); add("router", (HB, X, RO), 128 * 16, 1, 16, lo={TMAX} + 1); add("pick", (RO, FB, ID, WT, P, U), 16, 1, 16, lo={TMAX} + 1);''')
