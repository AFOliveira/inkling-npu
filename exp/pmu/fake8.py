# pretend 8-bit inputs: E experts (16 scales per token: (column >> 3) & 15), A attention rows (a scale per 48 columns, as the weights)
cl("inline void experts_input(global half *X", '''inline float8 fake_a(local float *S, int s, float8 x) { barrier(CLK_LOCAL_MEM_FENCE); float8 y = fabs(x); float4 z = fmax(y.lo, y.hi); z.lo = fmax(z.lo, z.hi); S[s * 16 + L] = fmax(z.s0, z.s1); barrier(CLK_LOCAL_MEM_FENCE); float b = 1e-9f; for (int k = 0; k < 6; k++) b = fmax(b, S[(s / 6 * 6 + k) * 16 + L]); b /= 127; return rint(x / b) * b; }
inline float8 fake_e(local float *S, int s, float8 x) { barrier(CLK_LOCAL_MEM_FENCE); float8 y = fabs(x), b = 1e-9f; int h = L >> 3;
#define MX(v) { float a0 = sub_group_reduce_max(h ? 0.f : y.s##v), a1 = sub_group_reduce_max(h ? y.s##v : 0.f); if (!L) { S[s * 16 + 2 * v] = a0; S[s * 16 + 2 * v + 1] = a1; } }
  MX(0) MX(1) MX(2) MX(3) MX(4) MX(5) MX(6) MX(7) barrier(CLK_LOCAL_MEM_FENCE);
#define MY(v) b.s##v = fmax(b.s##v, S[k * 16 + 2 * v + h]);
  for (int k = 0; k < 18; k++) { MY(0) MY(1) MY(2) MY(3) MY(4) MY(5) MY(6) MY(7) } b /= 127; return rint(x / b) * b; }
inline void experts_input(local float *S, global half *X''')
cl("int l = L; half8 e = convert_half8(x / XS); WH8(X + t * H + s * 128, e);", "int l = L; half8 e = convert_half8(x / XS); WH8(X + t * H + s * 128, e);" + (" e = convert_half8(fake_e(S, s, x) / XS);" if "E" in K else ""))
cl("if (i == 3) experts_input(X, XE, t, s, x); else WH8(X + (i * MT + t) * H + s * 128, convert_half8(x / XS));", "if (i == 3) experts_input(S, X, XE, t, s, x); else WH8(X + (i * MT + t) * H + s * 128, convert_half8(" + ("fake_a(S, s, x)" if "A" in K else "x") + " / XS));")
cl("experts_input(X, XE, t, s, x * inv(a[0]) * RF8(FB + MLP_NORM + s * 128));", "experts_input(S, X, XE, t, s, x * inv(a[0]) * RF8(FB + MLP_NORM + s * 128));")
if "A" in K: cl("convert_half8(x * inv(a[0]) / XS * RF8(FB + IN_NORM + (full ? i : 0) * H + s * 128))", "convert_half8(fake_a(S, s, x * inv(a[0]) / XS * RF8(FB + IN_NORM + (full ? i : 0) * H + s * 128)))")
F["gpu.py"] = F["gpu.py"].replace("loc(18 * 8)", "loc(18 * 16)")
