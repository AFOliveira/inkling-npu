i = F["gpu.cl"].index("  int k = get_group_id(0) + get_group_id(1) * 8; half8 x[9];"); j = F["gpu.cl"].index("}\n#endif\n// rows h.. h + R - 1 of a piece's 8")
F["gpu.cl"] = F["gpu.cl"][:i] + """  int k = get_group_id(0) + get_group_id(1) * 8; global char *d = ZI + k * ZROW; global const half *z = ZE + k * I; half8 m = 2e-3h;
  LOOP for (int c = 0; c < 1152; c += 384) { half8 x[3]; for (int i = 0; i < 3; i++) x[i] = RH8(z + c + i * 128); for (int i = 0; i < 3; i++) m = fmax(m, fabs(x[i])); }
  half4 m4 = fmax(m.lo, m.hi); m4.lo = fmax(m4.lo, m4.hi); half h_ = fmax(m4.s0, m4.s1); float b = h_; b /= 127; half q = 127 / h_ * .9995f; intel_sub_group_block_write((global uint *)(d + I), as_uint(b));
  LOOP for (int c = 0; c < 1152; c += 384) { half8 x[3]; for (int i = 0; i < 3; i++) x[i] = RH8(z + c + i * 128); for (int i = 0; i < 3; i++) { half8 y = rint(x[i] * (half8)q); intel_sub_group_block_write2((global uint *)(d + c + i * 128), (uint2)(as_uint(convert_char4(y.lo)), as_uint(convert_char4(y.hi)))); } }
""" + F["gpu.cl"][j:]
