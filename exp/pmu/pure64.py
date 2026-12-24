# `up` at 64 tokens reduced to reading: each piece once, or once per 4 pairs as the real one does
c = F["gpu.cl"]; i = c.index("SG kernel void up("); j = c.index("\n}\n", i) + 3
R = "{ uint a = 0; LOOP for (int k = 0; k < 36; k += 4) for (int i = 0; i < 4; i++) { uint2 v = intel_sub_group_block_read2((global const uint *)(W + (k + i) * 128)); a ^= v.x ^ v.y; } z ^= a; }"
B = {"once": R, "each": "LOOP for (int k = 0; k < q[2]; k += 4) " + R}[K]
F["gpu.cl"] = c[:i] + "SG kernel void up(global const uchar *EW, global const half *ES, global const half *XE, global half *ZE, global int *P) {\n  int ne = P[0]; uint z = 0; for (;;) { int c = claim(P + 1), e = c / 576; if (e >= ne) { if (z == 0x12345678) P[399] = 1; return; } int q[3] = {P[8 + 3 * e], P[9 + 3 * e], P[10 + 3 * e]}; global const uchar *W = EW + (long)q[0] * EXPERT + c % 576 * PIECE; " + B + " }\n}\n" + c[j:]
