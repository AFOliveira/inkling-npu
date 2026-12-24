# weights as 16-bit words of four nibbles: word k, lane l, nibble j of 256 columns is column (j * 4 + k) * 16 + l (j * 2 + k for the 128 columns of a `down` row). Values come out times 4096
cl("inline float sum8(float8 v)", '''// A 4-bit number becomes a half without a conversion (three moves on this GPU): its bits go to the top of the mantissa under the exponent of 16, which gives 16 + n
// for n = 0..15; the xor turns two's complement into n - 8 + 8
#define NIB(w) (as_half4((ushort4)(((w) & (ushort4)0x3C0) ^ (ushort4)0x4E00)) - OFF)
#define N0(w) NIB((w) << (ushort4)6)
#define N1(w) NIB((w) << (ushort4)2)
#define N2(w) NIB((w) >> (ushort4)2)
#define N3(w) NIB((w) >> (ushort4)6)
#define RW4(p) intel_sub_group_block_read_us4((global const ushort *)(p))
inline float sum8(float8 v)''')
# up, up1
cl("ev[j] = EVEN(x); od[j] = ODD(x); }", "ev[j] = x[0]; od[j] = x[1]; }"); cl("uchar8 w = intel_sub_group_block_read_uc8(W + c * 512 + i * 128); half8 lo = convert_half8(as_char8(w << (uchar8)4)), hi = convert_half8(as_char8(w & (uchar8)0xF0));", "ushort4 w = RW4(W + c * 512 + i * 128); half8 lo = (half8)(N0(w), N1(w)), hi = (half8)(N2(w), N3(w));")
cl("w##0 = intel_sub_group_block_read_uc8(p_); w##1 = intel_sub_group_block_read_uc8(p_ + 128); w##2 = intel_sub_group_block_read_uc8(p_ + 256); w##3 = intel_sub_group_block_read_uc8(p_ + 384);", "w##0 = RW4(p_); w##1 = RW4(p_ + 128); w##2 = RW4(p_ + 256); w##3 = RW4(p_ + 384);")
cl("#define LOW(u) convert_half8(as_char8((u) << (uchar8)4))\n#define HIGH(u) convert_half8(as_char8((u) & (uchar8)0xF0))", "#define LOW(u) (half8)(N0(u), N1(u))\n#define HIGH(u) (half8)(N2(u), N3(u))"); F["gpu.cl"] = F["gpu.cl"].replace("uchar8 w0, w1, w2, w3;", "ushort4 w0, w1, w2, w3;"); cl("ev = EVEN(x), od = ODD(x);", "ev = x[0], od = x[1];")
# down: a row's 128 columns are two words
cl("a[2 * i] += convert_float(hsum8((half8)(lo.lo, hi.lo) * x)); a[2 * i + 1] += convert_float(hsum8((half8)(lo.hi, hi.hi) * x));", "a[2 * i] += convert_float(hsum8((half8)(lo.s01, lo.s45, hi.s01, hi.s45) * x)); a[2 * i + 1] += convert_float(hsum8((half8)(lo.s23, lo.s67, hi.s23, hi.s67) * x));"); cl("half8 y = RH8(ZE + pr * I + m * 128), x = (half8)(y.s0246, y.s1357);", "half8 x = RH8(ZE + pr * I + m * 128);")
cl("uchar8 v[4]; for (int i = 0; i < 4; i++) v[i] = intel_sub_group_block_read_uc8(W + c * 512 + i * 128);", "ushort4 v[4]; for (int i = 0; i < 4; i++) v[i] = RW4(W + c * 512 + i * 128);")
cl("for (int i = 0; i < 8; i++) { uchar4 u = i & 1 ? v[i >> 1].hi : v[i >> 1].lo; half4 lo = convert_half4(as_char4(u << (uchar4)4)), hi = convert_half4(as_char4(u & (uchar4)0xF0)); for (int j = 0; j < N; j++) a[i][j] = MADI(lo, hi, y[j], a[i][j]); }", "for (int i = 0; i < 4; i++) { half8 lo = LOW(v[i]), hi = HIGH(v[i]), w = (half8)(lo.s01, lo.s45, hi.s01, hi.s45), z = (half8)(lo.s23, lo.s67, hi.s23, hi.s67); for (int j = 0; j < N; j++) { a[2 * i][j] += convert_float(hsum8(w * y[j])); a[2 * i + 1][j] += convert_float(hsum8(z * y[j])); } }")
# the macros LOW and HIGH come after `down`'s first use: move them up
c = F["gpu.cl"]; d = "#define LOW(u) (half8)(N0(u), N1(u))\n#define HIGH(u) (half8)(N2(u), N3(u))\n"; assert c.count(d) == 1; c = c.replace(d, ""); F["gpu.cl"] = c.replace("inline float sum8(float8 v)", d + "inline float sum8(float8 v)", 1)
