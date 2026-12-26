# track A, best version: smaller code for the small kernels (pieces fetch act exin gup qkv third mix out native of exp/pmu/a_parts). Use: python exp/pmu/mk.py NAME < exp/pmu/a_best.py
# --- fetch
i = F["gpu.cl"].index("  uint z = 0;\n  int g = get_group_id(0), T = U[0], q = U[1] + T;"); j = F["gpu.cl"].index("  if (z == 0x12345678 && q < 0) no[0] = 1;")
F["gpu.cl"] = F["gpu.cl"][:i] + """  uint8 z = 0; int g = get_group_id(0), T = U[0], q = U[1] + T, n = 0, m = 1; global const char *p = (global const char *)FB + g * 8192;
  if (what == 0) { if (g < 27) n = 16; else { int id[8] = {blk.x, blk.y, blk.z, blk.w, cfg.y, cfg.z, cfg.w, cfg.y}, j = g - 27; if (j < 7 && T <= 8) { p = (global const char *)(HN + id[j] * MT * H); n = 18; m = T; } } }
  else if (g < 4) { p = (global const char *)(HB + RP + g * 4096); n = 16; } else { int j = g - 4, h = j & 7, b = j >> 4; p = (global const char *)(j & 8 ? VC : KC) + (h * (cap / 16) + b * 4) * KVB; if (b * 64 < min(q, 256)) n = 16; }
  LOOP for (int i = 0; i < n * m; i += 2) { uint8 a = intel_sub_group_block_read8((global const uint *)(p + i * 512)), b = intel_sub_group_block_read8((global const uint *)(p + i * 512 + 512)); z ^= a ^ b; }
  if (z.s0 + z.s1 + z.s2 + z.s3 + z.s4 + z.s5 + z.s6 + z.s7 == 0x12345678 && q < 0) no[0] = 1;""" + F["gpu.cl"][j:].split("\n", 1)[1].join(["\n", ""])

# --- act
i = F["gpu.cl"].index("  int k = get_group_id(0) + get_group_id(1) * 8; half8 x[9];"); j = F["gpu.cl"].index("}\n#endif\n// rows h.. h + R - 1 of a piece's 8")
F["gpu.cl"] = F["gpu.cl"][:i] + """  int k = get_group_id(0) + get_group_id(1) * 8; global char *d = ZI + k * ZROW; global const half *z = ZE + k * I; half8 m = 2e-3h;
  LOOP for (int c = 0; c < 1152; c += 384) { half8 x[3]; for (int i = 0; i < 3; i++) x[i] = RH8(z + c + i * 128); for (int i = 0; i < 3; i++) m = fmax(m, fabs(x[i])); }
  half4 m4 = fmax(m.lo, m.hi); m4.lo = fmax(m4.lo, m4.hi); half h_ = fmax(m4.s0, m4.s1); float b = h_; b /= 127; half q = 127 / h_ * .9995f; intel_sub_group_block_write((global uint *)(d + I), as_uint(b));
  LOOP for (int c = 0; c < 1152; c += 384) { half8 x[3]; for (int i = 0; i < 3; i++) x[i] = RH8(z + c + i * 128); for (int i = 0; i < 3; i++) { half8 y = rint(x[i] * (half8)q); intel_sub_group_block_write2((global uint *)(d + c + i * 128), (uint2)(as_uint(convert_char4(y.lo)), as_uint(convert_char4(y.hi)))); } }
""" + F["gpu.cl"][j:]

# --- exin
i = F["gpu.cl"].index("  int l = L, h = l >> 3; WH8(X + t * H + s * 128, convert_half8(x / XS));"); j = F["gpu.cl"].index("// spread over all cores, 16 columns per thread")
F["gpu.cl"] = F["gpu.cl"][:i] + """  // via local memory each lane gets the 8 neighbouring columns that share its scale: they become the bytes 0..3 of two of its words, even columns in the first, odd ones 128 bytes on
  int l = L; WH8(X + t * H + s * 128, convert_half8(x / XS)); local float *T = S + 18 * 16; intel_sub_group_block_write8((local uint *)(T + s * 128), as_uint8(x)); barrier(CLK_LOCAL_MEM_FENCE); T += s * 128 + l * 8;
  float4 u = vload4(0, T), v = vload4(1, T), a = fmax(fabs(u), fabs(v)); a.lo = fmax(a.lo, a.hi); intel_sub_group_block_write((local uint *)(S + s * 16), as_uint(fmax(a.s0, a.s1))); barrier(CLK_LOCAL_MEM_FENCE);
  float m = 1e-9f; LOOP for (int k = 0; k < 18; k++) m = fmax(m, as_float(intel_sub_group_block_read((local const uint *)(S + k * 16)))); m /= 127; if (!s) ((global float *)(XE + t * XEROW + H))[l] = m;
  global uint *d = (global uint *)(XE + t * XEROW + (s >> 1) * 256 + (s & 1) * 64) + (l >> 3) * 8 + (l & 7); d[0] = as_uint(convert_char4(rint((float4)(u.s0, u.s2, v.s0, v.s2) / m))); d[32] = as_uint(convert_char4(rint((float4)(u.s1, u.s3, v.s1, v.s3) / m)));
}
""" + F["gpu.cl"][j:]
F["gpu.py"] = F["gpu.py"].replace("i(bound), i(loop), loc(18 * 16))", "i(bound), i(loop), loc(18 * 16 + H))").replace("""add("gate_norm", (FB, GX, XI, X, XE, i(i0), i(n), i(full), loc(18 * 16))""", """add("gate_norm", (FB, GX, XI, X, XE, i(i0), i(n), i(full), loc(18 * 16 + H))""")

# --- gup
cl("""  UP(0, 0) UP(0, 8) UP(1, 0) UP(1, 8) UP(2, 0) UP(2, 8) UP(3, 0) UP(3, 8)
  global float *x = GX""", """  LOOP for (int q = 0; q < 4; q++) { z.s0 = z4[q]; w += q ? 256 : 0; UP(0, 0) UP(0, 8) }
  global float *x = GX""")
cl("float4 z = as_float4(intel_sub_group_block_read4((global const uint *)(GZ + (i * MT + t) * 64))); float f = 0, g = 0;", "float4 z = as_float4(intel_sub_group_block_read4((global const uint *)(GZ + (i * MT + t) * 64))); float z4[4] = {z.s0, z.s1, z.s2, z.s3}; float f = 0, g = 0;")

# --- qkv
i = F["gpu.cl"].index("  else { int h = j - 40; float r = RF1(y + R_R + h * 16);"); j = F["gpu.cl"].index("}\n#endif\n// Attention: one key head and its three query heads.")
F["gpu.cl"] = F["gpu.cl"][:i] + """  else { int h = (j - 40) / BS, part = (j - 40) % BS; float r = RF1(y + R_R + h * 16); r *= fmin(1.f, 8 * rsqrt(sub_group_reduce_add(r * r) + 1e-9f)) * tau;
    LOOP for (int c = max(part * (1024 / BS), max(0, 1023 - p) & ~127); c < (part + 1) * (1024 / BS); c += 128) { float8 a = 0;
      LOOP for (int k = 0; k < 16; k += 4) { half8 u[4]; for (int i = 0; i < 4; i++) u[i] = RH8(HB + RP + (k + i) * 1024 + c); for (int i = 0; i < 4; i++) a += sub_group_shuffle(r, k + i) * F8(u[i]); } WF8(B + (t * 24 + h) * 1056 + 16 + c, a); } }
""" + F["gpu.cl"][j:]
cl("// per token 64 pieces: 24 queries", "#define BS 4\n// per token 136 pieces: 24 queries"); py("KC, VC, B, U, i(full), i(cap)), 64 * 16, 1, 16)", "KC, VC, B, U, i(full), i(cap)), 136 * 16, 1, 16)")

# --- third
c = F["gpu.cl"]; a, b = c.index("SG kernel void gate_down("), c.index("// Y [t][step] = X W' for INT4 rows with a scale per 48 columns"); m = c[a:b]
m = m.replace("get_group_id(1) % ni", "get_group_id(1) - third(get_group_id(1), ni) * ni").replace("get_group_id(1) / ni", "third(get_group_id(1), ni)")
F["gpu.cl"] = c[:a] + m + c[b:]
cl("inline float inv(float ss)", "inline int third(int g, int ni) { return ni == 1 ? g : g * 21846 >> 16; }      /* g / ni for ni = 1 or 3: a real division is 1 KB of code */\ninline float inv(float ss)")

# --- mix
c = F["gpu.cl"]
i = c.index("inline void softmax(float *a, int n)"); c = c[:i] + """// The same for up to 16 numbers at once, one per lane and added in the same order. Small code matters: what runs in a layer visit should fit in the 96 KB instruction cache
inline float total(local float *S, float v) {
  intel_sub_group_block_write((local uint *)(S + get_sub_group_id() * 16), as_uint(v)); barrier(CLK_LOCAL_MEM_FENCE); float8 a = as_float8(intel_sub_group_block_read8((local const uint *)S)); float2 e = as_float2(intel_sub_group_block_read2((local const uint *)(S + 256)));
  a.s0 += e.x; a.s1 += e.y; a += as_float8(intel_sub_group_block_read8((local const uint *)(S + 128))); barrier(CLK_LOCAL_MEM_FENCE); float4 b = a.lo + a.hi; e = b.lo + b.hi; return e.x + e.y;
}
// softmax over the lanes 0.. n - 1 and over the m after them
inline float weights(float v, int n, int m) {
  int l = L, a = l < n; float x = sub_group_reduce_max(a ? v : -1e30f), y = sub_group_reduce_max(!a && l < n + m ? v : -1e30f), z = 0, u = 0; v = exp((v - (a ? x : y)) / 48);
  LOOP for (int i = 0; i < n + m; i++) { float w = sub_group_broadcast(v, i); if (i < n) z += w; else u += w; } return v / (a ? z : u);
}
""" + c[i:]
i = c.index("// residual attention, loop gates and norms -> matrix inputs X"); j = c.index("#endif\n// Y [t][step] = X W' for INT4 rows with a scale per 48 columns")
c = c[:i] + """// Residual attention: the mix of n earlier states (and of `part`, if `own`) by their products with q0; in loops also of the two message states with q1. For loops both go to GX with
// their scales to GS, else the mix comes back with its scale in *norm
inline float8 mix(global const float *HN, global const float *q0, global const float *q1, int4 blk, int4 cfg, int n, int own, float8 part, int loop, global float *GX, global float *GS, int i, int t, int s, local float *S, float *norm) {
  int l = L, m = n + own, id = l < cfg.x ? (l == 0 ? blk.x : l == 1 ? blk.y : l == 2 ? blk.z : blk.w) : cfg.y; id = l == m ? cfg.z : l == m + 1 ? cfg.w : id; float v = own ? sub_group_reduce_add(sum8(part * part)) : 0.f, pn = 1, u = 0; float8 x = 0; global float *g = GX + (i * MT + t) * 2 * H + s * 128;
  LOOP for (int p = 0; p <= loop; p++) { float8 q = RF8((p ? q1 : q0) + s * 128); if (own && !p) { float y = sub_group_reduce_add(sum8(part * q)); v = l == n ? y : v; }
    LOOP for (int k = p ? m : 0; k < (p ? m + 2 : n); k++) { float y = sub_group_reduce_add(sum8(RF8(HN + ST(sub_group_broadcast(id, k))) * q)); v = l == k ? y : v; } }
  v = total(S, v); if (own) { pn = inv(sub_group_broadcast(v, 15)); v = l == n ? v * pn : v; } v = weights(v, m, 2 * loop);
  LOOP for (int p = 0; p <= loop; p++) { x = 0; if (own && !p) x = sub_group_broadcast(v, n) * pn * part;
    LOOP for (int k = p ? m : 0; k < (p ? m + 2 : n); k++) x += sub_group_broadcast(v, k) * RF8(HN + ST(sub_group_broadcast(id, k)));
    float y = sub_group_reduce_add(sum8(x * x)); u = l == p ? y : u; if (loop) WF8(g + p * H, x); }
  u = inv(total(S, u)); if (loop && !s && l < 2) GS[(i * MT + t) * 2 + l] = u; *norm = sub_group_broadcast(u, 0); return x;
}
// residual attention, loop gates and norms -> matrix inputs X [query|key|value][t][H].  cfg = blocks before this visit, source state, message states 0 and 1
SG kernel void pre(global const float *HN, global const float *FB, global char *XI, global half *X, global float *GX, global float *GS, int4 blk, int4 cfg, int full, int loop, local float *S) {
  int ni = full || loop ? 3 : 1, t = third(get_group_id(1), ni), i = get_group_id(1) - t * ni, s = get_sub_group_id(); float n; float8 x = mix(HN, FB + ATTN_Q + (full ? i : 0) * H, FB + MSG_Q + i * H, blk, cfg, cfg.x + 1, 0, (float8)0, loop, GX, GS, i, t, s, S, &n);
  if (!loop) rows_input(S, X + (i * MT + t) * H, XI + (i * MT + t) * XIROW, s, x * n / XS * RF8(FB + IN_NORM + (full ? i : 0) * H + s * 128));
}
""" + c[j:]
i = c.index("  int t = get_group_id(1), s = get_sub_group_id(), l = L, pos = U[1], n = cfg.x, id[5]"); j = c.index("SG kernel void router(")
c = c[:i] + """  int t = get_group_id(1), s = get_sub_group_id(), pos = U[1]; float n;
  float8 x = RF8(AY + t * H + s * 128), part = x; global const float *Y0 = AY + s * 128; global half *R = AR + s * 128; LOOP for (int k = 0; k < 4; k++) part += RF8(FB + ATTN_CONV + k * H + s * 128) * PAST(Y0, H, R, H, k);
  WH8(R + ((pos + t) & (RR - 1)) * H, convert_half8(x)); part *= 0.4472135955f; if (!bound) part += RF8(HS + ST(cfg.y)); WF8(PART + t * H + s * 128, part);
  x = mix(HN, FB + MLP_Q, FB + MSG_Q + 3 * H, blk, cfg, cfg.x + bound, 1, part, loop, GX, GS, 3, t, s, S, &n); if (!loop) experts_input(S, X, XE, t, s, x * n * RF8(FB + MLP_NORM + s * 128));
}
""" + c[j:]
a = "float a[1] = {sum8(x * x)}; wsum(S, a, 1); x *= inv(a[0]) * RF8(FB + (i == 3"; assert c.count(a) == 1; c = c.replace(a, "x *= inv(total(S, sub_group_reduce_add(sum8(x * x)))) * RF8(FB + (i == 3")
i = c.index("inline void to_gate("); j = c.index("#define ST(i)"); c = c[:i] + c[j:]; F["gpu.cl"] = c

# --- out
i = F["gpu.cl"].index("      for (int r = 0; r < 4; r++) w[r] = (half8)(NIBZ(u[r] << (ushort4)6, z[r])"); j = F["gpu.cl"].index("  for (int j = 0; j < N; j++) for (int r = 0; r < 4; r++) { float v = TOTAL(a[r][j]);")
F["gpu.cl"] = F["gpu.cl"][:i] + "      LOOP for (int h = 0; h < 2; h++) { for (int r = 0; r < 4; r++) { w[r] = (half8)(NIBZ(u[r] << (ushort4)6, z[r]), NIBZ(u[r] << (ushort4)2, z[r])); u[r] >>= (ushort4)8; } for (int j = 0; j < N; j++) { half8 x = RH8(x0 + (t + j) * cols + c + h * 128); for (int r = 0; r < 4; r++) a[r][j] = chain(w[r], x, a[r][j]); } } } } \\\n" + F["gpu.cl"][j:]

# --- native
# x / b -> x * (1 / b): a full division is 20 instructions per vector. Only ties can round differently, the same way in every batch
cl("x = rint(x / b); intel_sub_group_block_write2((global uint *)(XI", "x = rint(x * native_recip(b)); intel_sub_group_block_write2((global uint *)(XI")
cl("float b = scale8(q); char8 y8 = convert_char8(rint(q / b));", "float b = scale8(q); char8 y8 = convert_char8(rint(q * native_recip(b)));")
cl("float b = scale8(z); char8 y8 = convert_char8(rint(z / b));", "float b = scale8(z); char8 y8 = convert_char8(rint(z * native_recip(b)));")
cl("v = exp((v - (a ? x : y)) / 48);", "v = native_exp((v - (a ? x : y)) * (1 / 48.f));")
cl("return v / (a ? z : u);", "return v * native_recip(a ? z : u);")
cl("d[0] = as_uint(convert_char4(rint((float4)(u.s0, u.s2, v.s0, v.s2) / m))); d[32] = as_uint(convert_char4(rint((float4)(u.s1, u.s3, v.s1, v.s3) / m)));", "m = native_recip(m); d[0] = as_uint(convert_char4(rint((float4)(u.s0, u.s2, v.s0, v.s2) * m))); d[32] = as_uint(convert_char4(rint((float4)(u.s1, u.s3, v.s1, v.s3) * m)));")

