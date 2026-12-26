i = F["gpu.cl"].index("  uint z = 0;\n  int g = get_group_id(0), T = U[0], q = U[1] + T;"); j = F["gpu.cl"].index("  if (z == 0x12345678 && q < 0) no[0] = 1;")
F["gpu.cl"] = F["gpu.cl"][:i] + """  uint8 z = 0; int g = get_group_id(0), T = U[0], q = U[1] + T, n = 0, m = 1; global const char *p = (global const char *)FB + g * 8192;
  if (what == 0) { if (g < 27) n = 16; else { int id[8] = {blk.x, blk.y, blk.z, blk.w, cfg.y, cfg.z, cfg.w, cfg.y}, j = g - 27; if (j < 7 && T <= 8) { p = (global const char *)(HN + id[j] * MT * H); n = 18; m = T; } } }
  else if (g < 4) { p = (global const char *)(HB + RP + g * 4096); n = 16; } else { int j = g - 4, h = j & 7, b = j >> 4; p = (global const char *)(j & 8 ? VC : KC) + (h * (cap / 16) + b * 4) * KVB; if (b * 64 < min(q, 256)) n = 16; }
  LOOP for (int i = 0; i < n * m; i += 2) { uint8 a = intel_sub_group_block_read8((global const uint *)(p + i * 512)), b = intel_sub_group_block_read8((global const uint *)(p + i * 512 + 512)); z ^= a ^ b; }
  if (z.s0 + z.s1 + z.s2 + z.s3 + z.s4 + z.s5 + z.s6 + z.s7 == 0x12345678 && q < 0) no[0] = 1;""" + F["gpu.cl"][j:].split("\n", 1)[1].join(["\n", ""])
