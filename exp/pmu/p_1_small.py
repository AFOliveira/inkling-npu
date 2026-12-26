# edits for mk.py (python exp/pmu/mk.py NAME base1 < exp/pmu/p_1_small.py): the smaller kernels of batches of more than 8 tokens. PARTS: which of the parts, all by default
import os; PARTS = os.environ.get("PARTS", "fetch router attn").split()
if "fetch" in PARTS:
    # with more than 8 tokens nothing runs beside it (the next kernel is of the other program), and what it read has left the cache long before it is needed
    py("""i(cap), i(what), P), n * 16, 1, 16, par=par)""", """i(cap), i(what), P), n * 16, 1, 16, par=par, hi=8)""")
    py("""add("rows4m", (AW, XI, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 1, lo=9)""", """add("rows4m", (AW, XI, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 0, lo=9)""")
    py("""add("upm", (s.EW[l], ES, XE, ZE, P), 512 * 16, 0, 16, 1, v < 47, 9)""", """add("upm", (s.EW[l], ES, XE, ZE, P), 512 * 16, 0, 16, 1, 0, 9)""")
if "attn" in PARTS:
    # the distance bias calculated where it is used, one barrier per round instead of two, values requested before the scores are worked out
    cl("""intel_sub_group_block_write2(d, (uint2)(as_uint(y8.lo), as_uint(y8.hi))); intel_sub_group_block_write(d + 32, as_uint(b)); }
  else if""", """intel_sub_group_block_write2(d, (uint2)(as_uint(y8.lo), as_uint(y8.hi))); intel_sub_group_block_write(d + 32, as_uint(b));
    float r = RF1(y + R_R + j * 16); intel_sub_group_block_write(d + 48, as_uint(r * (fmin(1.f, 8 * rsqrt(sub_group_reduce_add(r * r) + 1e-9f)) * tau))); }      /* for attn4: the 16 factors of its distance bias */
  else if""")
    cl("// per token 136 pieces: 24 queries, 8 keys, 8 values, 24 rows of the distance bias", "// per token 136 pieces: 24 queries, 8 keys, 8 values, 24 rows of the distance bias. Only the first 40 before `attn4`, which calculates the bias itself")
    c = F["gpu.cl"]; a = c.index("// Near, many tokens: 4 threads per head for four tokens"); b = c.index("#endif\n#ifndef BIG\n// attention output -> residual part"); F["gpu.cl"] = c[:a] + r"""// Near, many tokens: 4 threads per head for four tokens, which take the strands one after another. The distance bias is calculated here, from 16 factors per query: as a table of all queries and distances
// it was 26 MB per visit, too much for the cache. HP: [columns moved by 0 or 1, because block loads begin at even ones][factor][32 zeros, 1024 distances, 32 zeros]. Two buffers in turn for the weights: one barrier per round
#define HPW 1088
#define FROM(n) inline float from##n(half2 x) { float y; __asm__("mov (M1, 16) %0(0,0)<1> %1(0," #n ")<1;1,0>" : "=rw"(y) : "rw"(x)); return y; }      /* 16 numbers from the n-th on as fp32; intel_sub_group_shuffle_down takes three moves more */
FROM(0) FROM(1) FROM(2) FROM(3)
inline int slot(int d, int first, int at, int ring) { int x = at + d - first; return (x < ring ? x : x - ring) * KVB; }
#define QR(j) (Q0 + ((j) / 3 * 24 + (j) % 3) * 128)
#define BIAS(u) { float y = u == 0 ? from3(T[i]) : u == 1 ? from2(T[i]) : u == 2 ? from1(T[i]) : from0(T[i]); ALL(j, 3) e[u * 3 + j] = fma(sub_group_broadcast(r[u * 3 + j], i), y, e[u * 3 + j]); }
SG kernel void attn4(global const half *Q, global const uchar *KC, global const uchar *VC, global const half *HP, global const float *SK, global const float *Y, global half *O, global const int *U, int full, int cap, local uint *S) {
  int n = get_num_groups(1) / 8, g = get_group_id(1) / n, t = get_group_id(1) % n * 4, s = get_sub_group_id(), l = L, q = U[1] + t, lo = full ? 0 : max(0, q - 1023), last = (q + 3) / 16, ring = cap / 16, first = lo / 16, at1 = first % ring, turn = 0; float2 sum[12]; float qs[12];
  global const half *Q0 = Q + (t * 24 + g * 3) * 128; global const uchar *K0 = KC + g * ring * KVB, *V0 = VC + g * ring * KVB; local float *ST_ = (local float *)(S + 640); ALL(j, 12) { sum[j] = 0; qs[j] = sub_group_broadcast(RF1((global const float *)QR(j) + 32), 0) * QSC; }
  LOOP for (int k = 0; k < 16; k++) { float2 o[12]; float tot = 0; ALL(j, 12) o[j] = 0;
    LOOP for (int b = STRAND(lo, k); b <= last; b += 64) { int d = b + s * 16, at0 = 1039 - q + d * 16, c[12]; float ks, vs; uint8 v[4]; local uint *D = S + turn * 320; turn ^= 1; ALL(j, 12) c[j] = 0;
      if (d <= last) { int ph = slot(d, first, at1, ring); ks = KS(K0 + ph), vs = KS(V0 + ph);
        LOOP for (int h = 0; h < 2; h++) { uint z[12]; ALL(j, 12) z[j] = intel_sub_group_block_read((global const uint *)QR(j) + h * 16); uint8 k0 = RU8(K0 + ph + h * 1024), k1 = RU8(K0 + ph + h * 1024 + 512); K8N(4, k0, 0) K8N(4, k1, 8) } }
      ALL(m, 2) if (b + m * 16 <= last) v[m] = RU8(V0 + slot(b + m * 16, first, at1, ring) + s * 512);
      if (d <= last) { float a[12], e[12], x[16], y[16]; uchar b8[12]; ALL(j, 12) e[j] = 0; ALL(j, 16) x[j] = y[j] = 0;
        if (at0 > 0) { int w = at0 + 13; global const ushort *R = (global const ushort *)HP + (w & 1) * 16 * HPW + (w & ~1); half2 T[16]; float r[12]; ALL(i, 16) T[i] = as_half2(intel_sub_group_block_read_us2(R + i * HPW)); ALL(j, 12) r[j] = RF1((global const float *)QR(j) + 48); ALL(i, 16) { BIAS(0) BIAS(1) BIAS(2) BIAS(3) } }
        ALL(u, 4) { int p = d * 16 + l - q - u; float m = p > 0 || (!full && p < -1023) ? 0.f : 1.f; ALL(j, 3) a[u * 3 + j] = m * native_exp2(mad(convert_float(c[u * 3 + j]) * ks, qs[u * 3 + j], EB(e[u * 3 + j]))); }
        ALL(j, 12) { y[j] = sub_group_reduce_add(a[j]); a[j] *= vs; x[j] = fmax(sub_group_reduce_max(a[j]), 1e-30f); } ALL(j, 12) { b8[j] = convert_uchar(mad(a[j], 255 * native_recip(x[j]), .5f)); x[j] *= 1 / 255.f; }
        ALL(i, 3) intel_sub_group_block_write_uc4((local uchar *)(D + s * 48 + i * 16), (uchar4)(b8[i * 4], b8[i * 4 + 1], b8[i * 4 + 2], b8[i * 4 + 3]));
        *(local float16 *)(D + 192 + s * 32) = (float16)(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10], x[11], 0, 0, 0, 0); *(local float16 *)(D + 208 + s * 32) = (float16)(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7], y[8], y[9], y[10], y[11], 0, 0, 0, 0); }
      barrier(CLK_LOCAL_MEM_FENCE); ALL(m, 2) if (b + m * 16 + 32 <= last) v[m + 2] = RU8(V0 + slot(b + m * 16 + 32, first, at1, ring) + s * 512);
      ALL(m, 4) if (b + m * 16 <= last) { uint w[3]; ALL(i, 3) w[i] = intel_sub_group_block_read((local const uint *)D + m * 48 + i * 16); float f = as_float(intel_sub_group_block_read((local const uint *)D + 192 + m * 32)); tot += as_float(intel_sub_group_block_read((local const uint *)D + 208 + m * 32));
        ALL(u, 4) { ADD4(u) ALL(j, 3) o[u * 3 + j] += CV4(x[j]) * sub_group_broadcast(f, u * 3 + j); } } }
    ALL(j, 12) sum[j] += o[j]; if (!s) intel_sub_group_block_write((local uint *)ST_ + k * 16, as_uint(tot)); }
  barrier(CLK_LOCAL_MEM_FENCE);
  ALL(j, 12) { int u = t + j / 3, d = (g * 3 + j % 3) * 128 + s * 32; float z = exp(SK[u * 88 + g * 3 + j % 3] - 40) + sub_group_reduce_add(ST_[l * 16 + j]); float2 y = as_float2(intel_sub_group_block_read2((global const uint *)(Y + u * ROWS + R_G + d))); intel_sub_group_block_write_us2((global ushort *)(O + u * 3072 + d), as_ushort2(convert_half2(sum[j] * ((1 / z) / (1 + exp(-y)))))); }
}
""" + c[b:]
    py("""        PS = D(MT, 24, 2176);""", """        a, w = np.zeros((16, 1024), h2), np.zeros((24, 2, 16, 1088), h2); HP = D(*w.shape, t=h2)      # for attn4: the 16 factors of the distance bias between zeros, and again moved by one column
        for l in range(24): s.copy(a.ctypes.data, s.HB[l] + 1240 * H * 2, a.nbytes); w[l, 0, :, 32:1056] = a; w[l, 1, :, :-1] = w[l, 0, :, 1:]
        s.copy(HP, w.ctypes.data, w.nbytes); PS = D(MT, 24, 2176);""")
    py("""add("qkv", (Y, SK, FB, HB, Q, KR, VR, KC, VC, B, U, i(full), i(cap)), 136 * 16, 1, 16); s.L.g_use(s.big);""", """qkv = lambda n, lo, hi, *at: s.L.g_where(add("qkv", (Y, SK, FB, HB, Q, KR, VR, KC, VC, B, U, i(full), i(cap)), n * 16, 1, 16, lo=lo, hi=hi), *at); far = s.FAR[-1][4] if full else 1 << 30; qkv(136, 1, 39, 0, 1 << 30); qkv(40, 40, MT, 0, far)      # attn4 makes its own distance bias
            if full: qkv(136, 40, MT, far, 1 << 30)
            s.L.g_use(s.big);""")
    py("""add("attn4", (*a, loc(768)), 4 * 16, 8, 4 * 16, 4, 0, lo, hi)""", """add("attn4", (*a[:3], HP + l * 2 * 16 * 1088 * 2, *a[4:], loc(896)), 4 * 16, 8, 4 * 16, 4, 0, lo, hi)""")
