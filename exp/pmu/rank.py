# pick: the rank of every expert by counting, all at once, instead of eight searches one after the other
c = F["gpu.cl"]; i = c.index("  p = 1 / (1 + "); j = c.index("  if (!l) for (int k = 0; k < 8; k++) { ID[t * 8 + k]"); ex = "native_exp" if "native_exp(-p)" in c else "exp"
c = c[:i] + f"  p = 1 / (1 + {ex}(-p)); float8 c = p + RF8(FB + GATE_BIAS); int8 n = 0; float w[8], z = 0; int ex[8]; const int8 me = (int8)(0, 16, 32, 48, 64, 80, 96, 112) + l;\n" + r'''#define CMP(q) { float v = sub_group_broadcast(c.s##q, o); int u = q * 16 + o; n -= (c < v) | ((c == v) & (me > u)); }
  LOOP for (int o = 0; o < 16; o++) { CMP(0) CMP(1) CMP(2) CMP(3) CMP(4) CMP(5) CMP(6) CMP(7) }
  LOOP for (int k = 0; k < 8; k++) { int8 h = n == k; ex[k] = sub_group_reduce_add(-(h.s0 * me.s0 + h.s1 * me.s1 + h.s2 * me.s2 + h.s3 * me.s3 + h.s4 * me.s4 + h.s5 * me.s5 + h.s6 * me.s6 + h.s7 * me.s7)); w[k] = sub_group_reduce_add(sum8(select((float8)0, p, h))); z += w[k]; }
''' + c[j:]; F["gpu.cl"] = c
