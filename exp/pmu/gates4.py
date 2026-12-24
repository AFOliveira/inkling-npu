# loop gates for large batches: 4 rows x 4 tokens (gate_down) and 4 tokens (gate_up) per thread. Which: "du"
zr = next(l for l in F["gpu.cl"].splitlines() if l.startswith("#define ZR(")); F["gpu.cl"] = F["gpu.cl"].replace(zr + "\n", ""); cl("inline float sum8(", zr + "\ninline float sum8(")
cl("SG kernel void gate_norm(", '''#endif
#ifdef BIG
// the same for large batches, four rows for four tokens per thread: the inputs of 128 tokens do not fit in the cache together, so read them a quarter as often. Same order of sums
#define ALL(i, n) __attribute__((opencl_unroll_hint(n))) for (int i = 0; i < n; i++)
SG kernel void gate_down4(global const half *HB, global const float *GX, global const float *GS, global float *GZ, int i0, int ni) {
  int r = get_group_id(0) * 4, i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni * 4; float o[2][16];
  ALL(h, 2) { global const half *d = HB + DOWN + ((i * 64 + r) * 2 + h) * H; global const float *x = GX + ((i * MT + t) * 2 + h) * H; float a[16]; ALL(k, 16) a[k] = 0;
    LOOP for (int c = 0; c < H; c += 256) { float p[16]; { half8 u[4]; float8 v[4]; ALL(k, 4) u[k] = RH8(d + k * 2 * H + c); ALL(k, 4) v[k] = RF8(x + k * 2 * H + c); ALL(k, 16) p[k] = sum8(F8(u[k >> 2]) * v[k & 3]); }
      { half8 u[4]; float8 v[4]; ALL(k, 4) u[k] = RH8(d + k * 2 * H + c + 128); ALL(k, 4) v[k] = RF8(x + k * 2 * H + c + 128); ALL(k, 16) a[k] += p[k] + sum8(F8(u[k >> 2]) * v[k & 3]); } }
    ALL(k, 16) o[h][k] = a[k]; }
  ALL(k, 16) { int j = i * MT + t + (k & 3); float a = sub_group_reduce_add(o[0][k] * GS[j * 2] + o[1][k] * GS[j * 2 + 1]); if (!L) GZ[j * 64 + r + (k >> 2)] = a; }
}
SG kernel void gate_up4(global const half *HB, global float *GX, global const float *GZ, int i0, int ni) {
  int b = get_group_id(0), i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni * 4; global const half *w = HB + FG + i * 128 * H + b * 1024; float4 z4[4]; float f[4] = {0, 0, 0, 0}, g[4] = {0, 0, 0, 0}; ALL(k, 4) z4[k] = as_float4(intel_sub_group_block_read4((global const uint *)(GZ + (i * MT + t + k) * 64)));
#define UP4(q, e) { float8 u = F8(RH8(w + (q * 16 + e) * 16)), v = F8(RH8(w + 64 * H + (q * 16 + e) * 16)); ALL(k, 4) { float4 z = z4[k]; float8 y = ZR(q, e); f[k] += sum8(u * y); g[k] += sum8(v * y); } }
  UP4(0, 0) UP4(0, 8) UP4(1, 0) UP4(1, 8) UP4(2, 0) UP4(2, 8) UP4(3, 0) UP4(3, 8)
  ALL(k, 4) { global float *x = GX + (i * MT + t + k) * 2 * H + b * 16; intel_sub_group_block_write((global uint *)x, as_uint((1 - th(f[k])) * RF1(x) + th(g[k]) * RF1(x + H))); }
}
#endif
#ifndef BIG
SG kernel void gate_norm(''')
W = globals().get("W", "du")
def big(name, args, gx4): return f'add("{name}", (HV, {args}), *A_, 1, 0, 1, 4), add("{name}", (HB, {args}), *A_, 1, 0, 5, 8)'
if "d" in W: py('two("gate_down", HV, HB, 4, (GX, GS, GZ, i(i0), i(n)), 64 * 16, n, 16);', 'add("gate_down", (HV, GX, GS, GZ, i(i0), i(n)), 64 * 16, n, 16, 1, 0, 1, 4); add("gate_down", (HB, GX, GS, GZ, i(i0), i(n)), 64 * 16, n, 16, 1, 0, 5, 8); s.L.g_use(s.big); add("gate_down4", (HB, GX, GS, GZ, i(i0), i(n)), 16 * 16, n, 16, 4, 0, 9, MT); s.L.g_use(s.main);')
if "u" in W: py('two("gate_up", HV, HB, 4, (GX, GZ, i(i0), i(n)), 144 * 16, n, 16);', 'add("gate_up", (HV, GX, GZ, i(i0), i(n)), 144 * 16, n, 16, 1, 0, 1, 4); add("gate_up", (HB, GX, GZ, i(i0), i(n)), 144 * 16, n, 16, 1, 0, 5, 8); s.L.g_use(s.big); add("gate_up4", (HB, GX, GZ, i(i0), i(n)), 144 * 16, n, 16, 4, 0, 9, MT); s.L.g_use(s.main);')
