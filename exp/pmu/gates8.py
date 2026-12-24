# gates: a thread reads its weights once for up to 8 tokens
c = F["gpu.cl"]; i = c.index("SG kernel void gate_down("); j = c.index("inline void experts_input("); 
c = c[:i] + r'''#define FEW(M) switch (min(8, U[0] - t)) { case 1: M(1) break; case 2: M(2) break; case 3: case 4: M(4) break; default: M(8) }      /* rounded up: the extra tokens' results are never read */
#define DOWNG(N) { float a[N], b[N]; for (int j = 0; j < N; j++) a[j] = b[j] = 0; \
  LOOP for (int c = 0; c < H; c += 128) { float8 u = F8(RH8(d + c)), v = F8(RH8(d + H + c)); for (int j = 0; j < N; j++) { a[j] += sum8(u * RF8(x + j * 2 * H + c)); b[j] += sum8(v * RF8(x + j * 2 * H + H + c)); } } \
  for (int j = 0; j < N; j++) { float z = sub_group_reduce_add(a[j] * GS[(i * MT + t + j) * 2] + b[j] * GS[(i * MT + t + j) * 2 + 1]); if (!L) GZ[(i * MT + t + j) * 64 + r] = z; } }
SG kernel void gate_down(global const half *HB, global const float *GX, global const float *GS, global float *GZ, global const int *U, int i0, int ni) {
  int r = get_group_id(0), i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni * 8; global const half *d = HB + DOWN + (i * 64 + r) * 2 * H; global const float *x = GX + (i * MT + t) * 2 * H; FEW(DOWNG)
}
''' + c[j:]
i = c.index("SG kernel void gate_up("); j = c.index("SG kernel void gate_norm(")
c = c[:i] + r'''#define Z8(z, e) (float8)(sub_group_broadcast(z, e), sub_group_broadcast(z, e + 1), sub_group_broadcast(z, e + 2), sub_group_broadcast(z, e + 3), sub_group_broadcast(z, e + 4), sub_group_broadcast(z, e + 5), sub_group_broadcast(z, e + 6), sub_group_broadcast(z, e + 7))
#define UPG(N) { float f[N], g[N]; for (int j = 0; j < N; j++) f[j] = g[j] = 0; \
  LOOP for (int q = 0; q < 64; q += 8) { float8 u = F8(RH8(w + q * 16)), v = F8(RH8(w + 64 * H + q * 16)); for (int j = 0; j < N; j++) { float z = RF1(GZ + (i * MT + t + j) * 64 + (q & ~15)); float8 y = q & 8 ? Z8(z, 8) : Z8(z, 0); f[j] += sum8(u * y); g[j] += sum8(v * y); } } \
  for (int j = 0; j < N; j++) { global float *x = GX + (i * MT + t + j) * 2 * H + b * 16; intel_sub_group_block_write((global uint *)x, as_uint((1 - th(f[j])) * RF1(x) + th(g[j]) * RF1(x + H))); } }
SG kernel void gate_up(global const half *HB, global float *GX, global const float *GZ, global const int *U, int i0, int ni) {
  int b = get_group_id(0), i = i0 + get_group_id(1) % ni, t = get_group_id(1) / ni * 8; global const half *w = HB + FG + i * 128 * H + b * 1024; FEW(UPG)
}
''' + c[j:]; F["gpu.cl"] = c
py('two("gate_down", HV, HB, 4, (GX, GS, GZ, i(i0), i(n)), 64 * 16, n, 16); two("gate_up", HV, HB, 4, (GX, GZ, i(i0), i(n)), 144 * 16, n, 16)', 'add("gate_down", (HV, GX, GS, GZ, U, i(i0), i(n)), 64 * 16, n, 16, 8, 0, 1, 8); add("gate_down", (HB, GX, GS, GZ, U, i(i0), i(n)), 64 * 16, n, 16, 8, 0, 9); add("gate_up", (HV, GX, GZ, U, i(i0), i(n)), 144 * 16, n, 16, 8, 0, 1, 8); add("gate_up", (HB, GX, GZ, U, i(i0), i(n)), 144 * 16, n, 16, 8, 0, 9)')
