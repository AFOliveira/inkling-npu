import re
C = open("exp/pmu/v/d1_64/gpu.cl").read(); G = open("exp/pmu/v/d1_64/gpu.py").read()
def c(a, b, n=1):
    global C; assert C.count(a) == n, (a[:90], C.count(a)); C = C.replace(a, b)
def g(a, b, n=1):
    global G; assert G.count(a) == n, (a[:90], G.count(a)); G = G.replace(a, b)
# ---- kernels
c("inline float th(float x)", "/* tanh without the compiler's long exact version */\ninline float th(float x)") if 0 else None
c("ROWS4(3, R3, 3, , )", "ROWS4(3, 4, 3, , )"); c("ROWS4(4, R3, 4, , )", "ROWS4(4, 4, 4, , )")
c("#define RH1(p) as_half(intel_sub_group_block_read_us((global const ushort *)(p)))\n", ""); c("#define RH8(p)", "#define RH1(p) as_half(intel_sub_group_block_read_us((global const ushort *)(p)))\n#define RH8(p)")
i = C.index("inline uint touch("); j = C.index("inline int claim("); C = C[:i] + C[j:]
# experts: what one thread claims lies in one piece of 4,608 bytes, in the order in which it is read
c("intel_sub_group_block_read_uc8(W + ((i & 1) + (i >> 1) * I) * 1152 + c * 128)", "intel_sub_group_block_read_uc8(W + c * 512 + i * 128)")
c("for (int i = 0; i < 8; i++) { uchar4 u = intel_sub_group_block_read_uc4(W + i * 576 + c * 64); half4", "uchar8 v[4]; for (int i = 0; i < 4; i++) v[i] = intel_sub_group_block_read_uc8(W + c * 512 + i * 128); \\\n    for (int i = 0; i < 8; i++) { uchar4 u = i & 1 ? v[i >> 1].hi : v[i >> 1].lo; half4")
i = C.index("// experts, first matrix and activation: threads take"); i2 = C.index("SG kernel void up("); j = C.index("#define DOWNN(N)")
sw = lambda M: f"    for (int k = 0; k < q[2]; k += 4) switch (min(4, q[2] - k)) {{ case 1: {M}(1) break; case 2: {M}(2) break; case 3: {M}(3) break; default: {M}(4) }} }}\n}}\n"
C = C[:i] + '''// Experts. Threads claim the next piece until none are left: 4,608 bytes in one stretch, which reads 9-20% faster than the same rows apart (host.c packs them so).
// NEXT also touches the piece 64 claims ahead, so that its address is already translated when a thread gets there
#define PIECE 4608
#define NEXT(counter, per, base) int c = claim(P + counter), e = c / (per), at = c % (per); if (e >= ne) { if (z == 0x12345678) P[399] = 1; return; } \\
  if (!L && c + 64 < ne * (per)) z ^= *(global const uint *)(EW + (long)P[8 + 3 * ((c + 64) / (per))] * EXPERT + base + (c + 64) % (per) * PIECE); \\
  int q[3] = {P[8 + 3 * e], P[9 + 3 * e], P[10 + 3 * e]}; global const uchar *W = EW + (long)q[0] * EXPERT + base + at * PIECE;
#define EXPERT 3981312
// first matrices (gate and up, 2 rows each per piece) and activation
SG kernel void up(global const uchar *EW, global const half *ES, global const half *XE, global half *ZE, global int *P) {
  int ne = P[0]; uint z = 0; for (;;) { NEXT(1, I / 2, 0) int r = at * 2; global const half *sc = ES + q[0] * 2 * H;
''' + sw("UPN") + C[j:]
i = C.index("SG kernel void down("); j = C.index("// weighted sum of each token's experts")
C = C[:i] + '''SG kernel void down(global const uchar *EW, global const half *ES, global const half *ZE, global float *YE, global int *P) {
  int ne = P[0]; uint z = 0; for (;;) { NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H;
''' + sw("DOWNN") + C[j:]
C = C.replace("half8 z[N]; for (int j = 0; j < N; j++) z[j] = RH8(ZE", "half8 y[N]; for (int j = 0; j < N; j++) y[j] = RH8(ZE").replace("MADI(lo, hi, z[j], a[i][j])", "MADI(lo, hi, y[j], a[i][j])")
open("src/gpu.cl", "w").write(C)
