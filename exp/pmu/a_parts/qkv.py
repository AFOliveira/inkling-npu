i = F["gpu.cl"].index("  else { int h = j - 40; float r = RF1(y + R_R + h * 16);"); j = F["gpu.cl"].index("}\n#endif\n// Attention: one key head and its three query heads.")
F["gpu.cl"] = F["gpu.cl"][:i] + """  else { int h = (j - 40) / BS, part = (j - 40) % BS; float r = RF1(y + R_R + h * 16); r *= fmin(1.f, 8 * rsqrt(sub_group_reduce_add(r * r) + 1e-9f)) * tau;
    LOOP for (int c = max(part * (1024 / BS), max(0, 1023 - p) & ~127); c < (part + 1) * (1024 / BS); c += 128) { float8 a = 0;
      LOOP for (int k = 0; k < 16; k += 4) { half8 u[4]; for (int i = 0; i < 4; i++) u[i] = RH8(HB + RP + (k + i) * 1024 + c); for (int i = 0; i < 4; i++) a += sub_group_shuffle(r, k + i) * F8(u[i]); } WF8(B + (t * 24 + h) * 1056 + 16 + c, a); } }
""" + F["gpu.cl"][j:]
cl("// per token 64 pieces: 24 queries", "#define BS 4\n// per token 136 pieces: 24 queries"); py("KC, VC, B, U, i(full), i(cap)), 64 * 16, 1, 16)", "KC, VC, B, U, i(full), i(cap)), 136 * 16, 1, 16)")
