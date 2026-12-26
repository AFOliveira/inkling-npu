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
