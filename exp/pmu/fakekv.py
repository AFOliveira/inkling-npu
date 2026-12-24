# pretend 8-bit queries (q), keys (k) and values (v), a scale per vector of 128
cl("// per token 64 pieces: 24 queries", '''inline float8 fake(float8 x) { float8 y = fabs(x); float4 a = fmax(y.lo, y.hi); a.lo = fmax(a.lo, a.hi); float b = sub_group_reduce_max(fmax(a.s0, a.s1)) / 127 + 1e-12f; return rint(x / b) * b; }
// per token 64 pieces: 24 queries''')
if "q" in K: cl("convert_half8(q * fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)) * tau)", "convert_half8(fake(q * fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)) * tau))")
if "v" in K: cl("half8 y = convert_half8(z * rsqrt(n / 128 + 1e-12f));", "half8 y = convert_half8(fake(z * rsqrt(n / 128 + 1e-12f)));")
if "k" in K: cl("half8 k = convert_half8(z * fmin(1.f, 22.627417f * rsqrt(n + 1e-9f)));", "half8 k = convert_half8(fake(z * fmin(1.f, 22.627417f * rsqrt(n + 1e-9f))));")
