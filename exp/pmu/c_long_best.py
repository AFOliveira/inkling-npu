# faster attention far back (track C). Apply with: mk.py NAME < exp/pmu/c_long_best.py; also needs python3 exp/pmu/c_long_gpu_c.py src/gpu.c (g_where, g_at)
cl("for (int i = 0; i < n; i++)\n", "for (int i = 0; i < (n); i++)\n")
# general far kernel: N tokens share the reads, TH threads (4 or 8) of 128 / TH columns; values in parts of 16 columns [8 parts][4 x 4 positions][16 columns][4 bytes]
cl("// four tokens: 4 threads, which take the strands one after another", r'''int __builtin_IB_dp4a_su(int c, int a, uint b) __attribute__((const));
#define DOTU(s, a, b) s = __builtin_IB_dp4a_su(s, as_int(a), b);
#define RU8(p) intel_sub_group_block_read8((global const uint *)(p))
#define KD(N, k, c_, e) ALL(j, 3 * N) DOT(c[j], k.c_, sub_group_broadcast(z[j], e))      /* query after query, not column after column: a product must not wait for the one just before it */
#define K8N(N, k, e) KD(N, k, s0, e) KD(N, k, s1, e + 1) KD(N, k, s2, e + 2) KD(N, k, s3, e + 3) KD(N, k, s4, e + 4) KD(N, k, s5, e + 5) KD(N, k, s6, e + 6) KD(N, k, s7, e + 7)
#define W4 float2
#define W8 float
#define RV4(p) RU8(p)
#define RV8(p) RU4(p)
#define VP(m, i) (i == 0 ? v[m].s0 : i == 1 ? v[m].s1 : i == 2 ? v[m].s2 : v[m].s3)
#define VH(m, i) (i == 0 ? v[m].s4 : i == 1 ? v[m].s5 : i == 2 ? v[m].s6 : v[m].s7)
#define WB(j, i) sub_group_broadcast(w[((j) * 4 + i) / 16], ((j) * 4 + i) % 16)
#define ADD4(u) int2 x[3]; ALL(j, 3) x[j] = 0; ALL(i, 4) { ALL(j, 3) DOTU(x[j].s0, VP(m, i), WB(u * 3 + j, i)) ALL(j, 3) DOTU(x[j].s1, VH(m, i), WB(u * 3 + j, i)) }
#define ADD8(u) int x[3]; ALL(j, 3) x[j] = 0; ALL(i, 4) ALL(j, 3) DOTU(x[j], VP(m, i), WB(u * 3 + j, i))
#define WR4(p, o) intel_sub_group_block_write2((global uint *)(p), as_uint2(o));
#define WR8(p, o) intel_sub_group_block_write((global uint *)(p), as_uint(o));
#define CV4(x) convert_float2(x)
#define CV8(x) convert_float(x)
#define UV4 uint8
#define UV8 uint4
#define PSTEP 2176
#define EB(x) (((x) - 40) * 1.44269504f)
#define QSC (0.08838834764f * 1.44269504f)
// integer scores -> weights in 8 bits relative to the block's largest, that scale, and the block's sum. Blocks far back need neither mask nor distance bias
#define SCORES(N, TH) { float a[3 * N], x[24], y[24]; uchar b8[24]; ALL(j, 24) { x[j] = 0; y[j] = 0; b8[j] = 0; } int at0 = 1039 - q + d * 16; \
        if (full && at0 < 0) { ALL(j, 3 * N) a[j] = native_exp2(mad(convert_float(c[j]) * ks, qs[j], EB(0.f))); } \
        else ALL(u, N) { int at = at0 - u, p = d * 16 + l - q - u; float m = p > 0 || (!full && p < -1023) ? 0.f : 1.f, e[3] = {EB(0.f), EB(0.f), EB(0.f)}; if (at >= 0) { global const float *R = B + ((t + u) * 24 + g * 3) * 1056 + min(at, 1039); ALL(j, 3) e[j] = EB(RF1(R + j * 1056)); } \
          ALL(j, 3) a[u * 3 + j] = m * native_exp2(mad(convert_float(c[u * 3 + j]) * ks, qs[u * 3 + j], e[j])); } \
        ALL(j, 3 * N) { y[j] = sub_group_reduce_add(a[j]); a[j] *= vs; x[j] = fmax(sub_group_reduce_max(a[j]), 1e-30f); } \
        ALL(j, 3 * N) { b8[j] = convert_uchar(mad(a[j], 255 * native_recip(x[j]), .5f)); x[j] *= 1 / 255.f; } \
        ALL(i, WQ(N) / 16) intel_sub_group_block_write_uc4(S8 + (s * WQ(N) + i * 16) * 4, (uchar4)(b8[i * 4], b8[i * 4 + 1], b8[i * 4 + 2], b8[i * 4 + 3])); \
        ALL(i, (3 * N + 7) / 8) { *(local float8 *)(SF + s * 2 * FQ(N) + i * 8) = (float8)(x[i * 8], x[i * 8 + 1], x[i * 8 + 2], x[i * 8 + 3], x[i * 8 + 4], x[i * 8 + 5], x[i * 8 + 6], x[i * 8 + 7]); \
          *(local float8 *)(SF + (s * 2 + 1) * FQ(N) + i * 8) = (float8)(y[i * 8], y[i * 8 + 1], y[i * 8 + 2], y[i * 8 + 3], y[i * 8 + 4], y[i * 8 + 5], y[i * 8 + 6], y[i * 8 + 7]); } }
#define WQ(N) (12 * (N) + 15 & ~15)
#define FQ(N) (3 * (N) + 15 & ~15)
// Far back: a group of threads per head and strand, for N tokens together; groups with other tokens and the same blocks run side by side and share them in the GPU cache. Each thread scores one block of keys, then the values of all these blocks are added up, each thread its own columns
#define ATTNF(N, TH, KEEP, H2) SG kernel void attnf_##N(global const half *Q, global const uchar *KC, global const uchar *VC, global const float *B, global float *P, global const int *U, int full, int cap, local uint *S) { \
  int n_ = get_num_groups(1) / 8, k_ = get_group_id(0) + get_group_id(1) * 16, t = k_ % n_ * N, k = k_ / n_ & 15, g = k_ / n_ >> 4, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023), last = (q + N - 1) / 16; \
  W##TH o[3 * N]; float tot[FQ(N) / 16], qs[3 * N]; uint2 qk[KEEP ? 3 * N : 1]; ALL(i, FQ(N) / 16) tot[i] = 0; ALL(j, 3 * N) { int i = ((t + j / 3) * 24 + g * 3 + j % 3) * 128; o[j] = 0; qs[j] = sub_group_broadcast(RF1((global const float *)(Q + i) + 32), 0) * QSC; if (KEEP) qk[KEEP ? j : 0] = RU2(Q + i); } \
  global const uchar *K0 = KC + g * (cap / 16) * KVB, *V0 = VC + g * (cap / 16) * KVB; local uchar *S8 = (local uchar *)S; local float *SF = (local float *)(S + TH * WQ(N)); \
  LOOP for (int b = STRAND(lo, k); b <= last; b += TH * 16) { int d = b + s * 16, ph = d % (cap / 16) * KVB; UV##TH v[TH]; \
    if (d <= last) { int c[3 * N]; ALL(j, 3 * N) c[j] = 0; uint8 kk[H2 ? 2 : 4]; if (!H2) ALL(i, H2 ? 2 : 4) kk[i] = RU8(K0 + ph + i * 512); float ks = KS(K0 + ph), vs = KS(V0 + ph); \
      __attribute__((opencl_unroll_hint(H2 ? 1 : 2))) for (int h = 0; h < 2; h++) { uint z[3 * N]; ALL(j, 3 * N) z[j] = KEEP ? (h ? qk[KEEP ? j : 0].s1 : qk[KEEP ? j : 0].s0) : intel_sub_group_block_read((global const uint *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128) + h * 16); \
        if (H2) ALL(i, 2) kk[i] = RU8(K0 + ph + h * 1024 + i * 512); K8N(N, kk[H2 ? 0 : h * 2], 0) K8N(N, kk[H2 ? 1 : h * 2 + 1], 8) } \
      SCORES(N, TH) } \
    barrier(CLK_LOCAL_MEM_FENCE); ALL(m, TH) if (b + m * 16 <= last) v[m] = RV##TH(V0 + (b + m * 16) % (cap / 16) * KVB + s * (2048 / TH)); \
    ALL(m, TH) if (b + m * 16 <= last) { uint w[WQ(N) / 16]; ALL(i, WQ(N) / 16) w[i] = intel_sub_group_block_read((local const uint *)S + m * WQ(N) + i * 16); float f[FQ(N) / 16]; ALL(i, FQ(N) / 16) { f[i] = as_float(intel_sub_group_block_read((local const uint *)SF + m * 2 * FQ(N) + i * 16)); tot[i] += as_float(intel_sub_group_block_read((local const uint *)SF + (m * 2 + 1) * FQ(N) + i * 16)); } \
      ALL(u, N) { ADD##TH(u) ALL(j, 3) o[u * 3 + j] += CV##TH(x[j]) * sub_group_broadcast(f[(u * 3 + j) / 16], (u * 3 + j) % 16); } } \
    barrier(CLK_LOCAL_MEM_FENCE); } \
  ALL(j, 3 * N) WR##TH(P + ((t + j / 3) * 24 + g * 3 + j % 3) * PSTEP + k * 128 + s * (128 / TH), o[j]) if (!s) ALL(i, FQ(N) / 16) { int j = i * 16 + l; if (j < 3 * N) P[((t + j / 3) * 24 + g * 3 + j % 3) * PSTEP + 2048 + k] = tot[i]; } }
KERNELS
// the strands' sums added up in order, divided by the total and gated
SG kernel void attn_sum(global const float *P, global const float *SK, global const float *Y, global half *O) {
  int j = get_group_id(0), t = get_group_id(1); global const float *D = P + (t * 24 + j) * PSTEP; float8 o = 0; float z = exp(SK[t * 88 + j] - 40) + sub_group_reduce_add(RF1(D + 2048));
  LOOP for (int k = 0; k < 16; k += 4) { float8 x[4]; ALL(i, 4) x[i] = RF8(D + (k + i) * 128); ALL(i, 4) o += x[i]; } WH8(O + t * 3072 + j * 128, convert_half8(o * ((1 / z) / (1 + exp(-RF8(Y + t * ROWS + R_G + j * 128))))));
}
// four tokens: 4 threads, which take the strands one after another''')
cl("KERNELS\n", "ATTNF(1, 4, 1, 0) ATTNF(2, 8, 1, 0) ATTNF(4, 8, 1, 0) ATTNF(8, 8, 0, 0)\n")      # the threads must be the same as in FAR in gpu.py
# (after c_long_d.py) short contexts under the same definition, the new value layout in qkv, and the choice by position in gpu.py
i, j = F["gpu.cl"].index("// one token: 16 threads, a strand each."), F["gpu.cl"].index("int __builtin_IB_dp4a_su"); F["gpu.cl"] = F["gpu.cl"][:i] + F["gpu.cl"][j:]
i, j = F["gpu.cl"].index("// four tokens: 4 threads, which take the strands one after another"), F["gpu.cl"].index("#endif", F["gpu.cl"].index("// four tokens: 4 threads, which take the strands one after another"))
F["gpu.cl"] = F["gpu.cl"][:i] + r'''// Near: one token, 16 threads per head, a strand each. All keys of a block are requested before any is used
SG kernel void attn1(ATT_ARGS) {
  int g = get_group_id(1) & 7, t = get_group_id(1) >> 3, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023); uint2 qh[3]; float qs[3], tot[3] = {0, 0, 0}; ALL(j, 3) { int i = (t * 24 + g * 3 + j) * 128; qh[j] = RU2(Q + i); qs[j] = sub_group_broadcast(RF1((global const float *)(Q + i) + 32), 0) * QSC; }
  float8 o[3] = {0, 0, 0}; global const uchar *K0 = (global const uchar *)KC + g * (cap / 16) * KVB, *V0 = (global const uchar *)VC + g * (cap / 16) * KVB;
  LOOP for (int b = STRAND(lo, s); b <= q / 16; b += 16) { int ph = b % (cap / 16) * KVB, c[3] = {0, 0, 0}; uint w[3]; float f[3];
    { uint8 k[4]; ALL(i, 4) k[i] = RU8(K0 + ph + i * 512); float ks = KS(K0 + ph), vs = KS(V0 + ph); ALL(h, 2) { uint z[3]; ALL(j, 3) z[j] = h ? qh[j].s1 : qh[j].s0; K8N(1, k[h * 2], 0) K8N(1, k[h * 2 + 1], 8) }
      int at = 1039 - q + b * 16, p = b * 16 + l; float m = p < lo || p > q ? 0.f : 1.f; ALL(j, 3) { float e = EB(0.f); if (at >= 0) e = EB(RF1(B + (t * 24 + g * 3 + j) * 1056 + min(at, 1039))); float a = m * native_exp2(mad(convert_float(c[j]) * ks, qs[j], e)); tot[j] += sub_group_reduce_add(a); a *= vs; float x = fmax(sub_group_reduce_max(a), 1e-30f); f[j] = x * (1 / 255.f);
        uint y = convert_uint(convert_uchar(mad(a, 255 * native_recip(x), .5f))) << (8 * (l & 3)); y |= intel_sub_group_shuffle_xor(y, 1); w[j] = y | intel_sub_group_shuffle_xor(y, 2); } }
    uint8 v[4]; ALL(i, 4) v[i] = RU8(V0 + ph + i * 512);
    int8 x[3]; ALL(j, 3) x[j] = 0;
#define D2(c, n, u) ALL(j, 3) DOTU(x[j].s##c, VP(n, i), sub_group_broadcast(w[j], i * 4)) ALL(j, 3) DOTU(x[j].s##u, VH(n, i), sub_group_broadcast(w[j], i * 4))
    ALL(i, 4) { D2(0, 0, 1) D2(2, 1, 3) D2(4, 2, 5) D2(6, 3, 7) } ALL(j, 3) o[j] += F8(x[j]) * f[j]; }
  ALL(j, 3) { intel_sub_group_block_write8((local uint *)(S + s * 384 + j * 128), as_uint8(o[j])); if (!l) S[6144 + j * 16 + s] = tot[j]; } barrier(CLK_LOCAL_MEM_FENCE);
  ALL(j, 3) tot[j] = 1 / (exp(SK[t * 88 + g * 3 + j] - 40) + sub_group_reduce_add(as_float(intel_sub_group_block_read((local const uint *)(S + 6144 + j * 16)))));
  for (int c = s; c < 24; c += 16) { float v = 0; for (int k = 0; k < 16; k++) v += as_float(intel_sub_group_block_read((local const uint *)(S + k * 384 + c * 16))); int d = (g * 3 + c / 8) * 128 + (c & 7) * 16 + l; O[t * 3072 + d] = convert_half(v * (tot[c / 8] / (1 + exp(-Y[t * ROWS + R_G + d])))); }
}
// Near, many tokens: 4 threads per head for four tokens, which take the strands one after another
SG kernel void attn4(global const half *Q, global const uchar *KC, global const uchar *VC, global const float *B, global const float *SK, global const float *Y, global half *O, global const int *U, int full, int cap, local uint *S) {
  int n = get_num_groups(1) / 8, g = get_group_id(1) / n, t = get_group_id(1) % n * 4, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023), last = (q + 3) / 16; float2 sum[12]; float qs[12]; ALL(j, 12) { sum[j] = 0; qs[j] = sub_group_broadcast(RF1((global const float *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128) + 32), 0) * QSC; }
  global const uchar *K0 = KC + g * (cap / 16) * KVB, *V0 = VC + g * (cap / 16) * KVB; local uchar *S8 = (local uchar *)S; local float *SF = (local float *)(S + 4 * WQ(4)), *ST_ = (local float *)(S + 384);
  LOOP for (int k = 0; k < 16; k++) { float2 o[12]; float tot = 0; ALL(j, 12) o[j] = 0;
    LOOP for (int b = STRAND(lo, k); b <= last; b += 64) { int d = b + s * 16, ph = d % (cap / 16) * KVB; uint8 v[2];
      if (d <= last) { int c[12]; ALL(j, 12) c[j] = 0; float ks = KS(K0 + ph), vs = KS(V0 + ph);
        LOOP for (int h = 0; h < 2; h++) { uint z[12]; ALL(j, 12) z[j] = intel_sub_group_block_read((global const uint *)(Q + ((t + j / 3) * 24 + g * 3 + j % 3) * 128) + h * 16); uint8 k0 = RU8(K0 + ph + h * 1024), k1 = RU8(K0 + ph + h * 1024 + 512); K8N(4, k0, 0) K8N(4, k1, 8) }
        SCORES(4, 4) }
      barrier(CLK_LOCAL_MEM_FENCE);
      LOOP for (int m2 = 0; m2 < 4; m2 += 2) { ALL(m, 2) if (b + (m2 + m) * 16 <= last) v[m] = RU8(V0 + (b + (m2 + m) * 16) % (cap / 16) * KVB + s * 512);
        ALL(m, 2) if (b + (m2 + m) * 16 <= last) { local const uint *Sm = (local const uint *)S + (m2 + m) * 48, *Fm = (local const uint *)SF + (m2 + m) * 32; uint w[3]; ALL(i, 3) w[i] = intel_sub_group_block_read(Sm + i * 16); float f[1] = {as_float(intel_sub_group_block_read(Fm))}; tot += as_float(intel_sub_group_block_read(Fm + 16)); ALL(u, 4) { ADD4(u) ALL(j, 3) o[u * 3 + j] += CV4(x[j]) * sub_group_broadcast(f[0], u * 3 + j); } } }
      barrier(CLK_LOCAL_MEM_FENCE); }
    ALL(j, 12) sum[j] += o[j]; if (!s) intel_sub_group_block_write((local uint *)ST_ + k * 16, as_uint(tot)); }
  barrier(CLK_LOCAL_MEM_FENCE);
  ALL(j, 12) { int u = t + j / 3, d = (g * 3 + j % 3) * 128 + s * 32; float z = exp(SK[u * 88 + g * 3 + j % 3] - 40) + sub_group_reduce_add(ST_[l * 16 + j]); float2 y = as_float2(intel_sub_group_block_read2((global const uint *)(Y + u * ROWS + R_G + d))); intel_sub_group_block_write_us2((global ushort *)(O + u * 3072 + d), as_ushort2(convert_half2(sum[j] * ((1 / z) / (1 + exp(-y)))))); }
}
''' + F["gpu.cl"][j:]
cl("if (v) { uchar8 u = as_uchar8(y8); D += p16 * 32; intel_sub_group_block_write_uc2(D, u.s01); intel_sub_group_block_write_uc2(D + 512, u.s23); intel_sub_group_block_write_uc2(D + 1024, u.s45); intel_sub_group_block_write_uc2(D + 1536, u.s67); }",
   "if (v) { uchar8 u = as_uchar8(y8); D += (p16 >> 2) * 64 + l * 4 + (p16 & 3); D[0] = u.s0; D[256] = u.s1; D[512] = u.s2; D[768] = u.s3; D[1024] = u.s4; D[1280] = u.s5; D[1536] = u.s6; D[1792] = u.s7; }")
# gpu.py: far kernels for the global layers from a position on that depends on the number of tokens (needs g_where and g_at in gpu.c)
py("U = a_(s.U); s.first = s.L.g_count()", "PS = D(MT, 24, 2176); U = a_(s.U); s.first = s.L.g_count()")
py('''add("attn1", (*a, loc(16 * 400)), 16 * 16, 8, 16 * 16, hi=39); add("attn4", (*a, loc(768)), 4 * 16, 8, 4 * 16, 4, lo=40); s.L.g_use(s.main)''',
   '''near = lambda lo, hi: add("attn1", (*a, loc(16 * 400)), 16 * 16, 8, 16 * 16, 1, 0, lo, hi) if hi < 40 else add("attn4", (*a, loc(768)), 4 * 16, 8, 4 * 16, 4, 0, lo, hi)
            if not full: near(1, 39); near(40, MT)
            for lo, hi, n, th, at in s.FAR if full else ():                  # the global layers from position `at` on: threads share what they read, and the strands are added up afterwards
                s.L.g_where(near(lo, hi), 0, at); s.L.g_where(add(f"attnf_{n}", (Q, KC, VC, B, PS, U, i(full), i(cap), loc(2048)), 16 * 16 * th, 8, 16 * th, n, 0, lo, hi), at, 1 << 30); s.L.g_where(add("attn_sum", (PS, SK, Y, O), 24 * 16, 1, 16, 1, 0, lo, hi), at, 1 << 30)
            s.L.g_use(s.main)''')
py("    def __init__(s, path, ctx_len=4096,", "    FAR = (1, 1, 1, 4, 9000), (2, 2, 2, 8, 7000), (3, 4, 4, 8, 2200), (5, 39, 8, 8, 2000), (40, MT, 8, 8, 9000)      # tokens from, to; tokens per group, its threads; from which position (exp/pmu/c_long_test.py)\n    def __init__(s, path, ctx_len=4096,")
py("s.turn(n); s.at = time.perf_counter();", "s.turn(n); s.L.g_at(s.n); s.at = time.perf_counter();")
if "s.cache(cap), s.cache(cap)" not in F["gpu.py"]: py("*(a_(s.buf((8, cap // 16, 2112), np.uint8)) for _ in 'kv')", "*(D(8, cap // 16, 2112, t=np.uint8) if full else a_(s.buf((8, cap // 16, 2112), np.uint8)) for _ in 'kv')")      # the big caches in GPU-only memory: attention 5-20% faster from 32,000 tokens on, the same below; with track D's cache() they stay shared memory, because it clears them from the CPU
