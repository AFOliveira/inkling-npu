i = F["gpu.cl"].index("  int l = L, h = l >> 3; WH8(X + t * H + s * 128, convert_half8(x / XS));"); j = F["gpu.cl"].index("// spread over all cores, 16 columns per thread")
F["gpu.cl"] = F["gpu.cl"][:i] + """  // via local memory each lane gets the 8 neighbouring columns that share its scale: they become the bytes 0..3 of two of its words, even columns in the first, odd ones 128 bytes on
  int l = L; WH8(X + t * H + s * 128, convert_half8(x / XS)); local float *T = S + 18 * 16; intel_sub_group_block_write8((local uint *)(T + s * 128), as_uint8(x)); barrier(CLK_LOCAL_MEM_FENCE); T += s * 128 + l * 8;
  float4 u = vload4(0, T), v = vload4(1, T), a = fmax(fabs(u), fabs(v)); a.lo = fmax(a.lo, a.hi); intel_sub_group_block_write((local uint *)(S + s * 16), as_uint(fmax(a.s0, a.s1))); barrier(CLK_LOCAL_MEM_FENCE);
  float m = 1e-9f; LOOP for (int k = 0; k < 18; k++) m = fmax(m, as_float(intel_sub_group_block_read((local const uint *)(S + k * 16)))); m /= 127; if (!s) ((global float *)(XE + t * XEROW + H))[l] = m;
  global uint *d = (global uint *)(XE + t * XEROW + (s >> 1) * 256 + (s & 1) * 64) + (l >> 3) * 8 + (l & 7); d[0] = as_uint(convert_char4(rint((float4)(u.s0, u.s2, v.s0, v.s2) / m))); d[32] = as_uint(convert_char4(rint((float4)(u.s1, u.s3, v.s1, v.s3) / m)));
}
""" + F["gpu.cl"][j:]
F["gpu.py"] = F["gpu.py"].replace("i(bound), i(loop), loc(18 * 16))", "i(bound), i(loop), loc(18 * 16 + H))").replace("""add("gate_norm", (FB, GX, XI, X, XE, i(i0), i(n), i(full), loc(18 * 16))""", """add("gate_norm", (FB, GX, XI, X, XE, i(i0), i(n), i(full), loc(18 * 16 + H))""")
