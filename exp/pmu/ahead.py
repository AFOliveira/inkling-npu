# more than 8 tokens: HELP of the 1024 threads read the weights into the cache, up to WINDOW pieces ahead of the workers
cl("#define DROW(i)", f'''inline int look(global int *c) {{ int v = 0; if (!L) v = atomic_or(c, 0); return sub_group_broadcast(v, 0); }}
inline void ahead_of(global const uchar *EW, global int *P, int counter, int per, long base) {{
  int all = P[0] * per, now = look(P + counter); uint z = 0;
  LOOP for (;;) {{ int c = claim(P + counter + 2); if (c >= all) break; if (c >= now + {WINDOW}) LOOP while (c >= (now = look(P + counter)) + {WINDOW}); if (c < now + {MARGIN}) {{ now = look(P + counter); if (c < now) {{ if (!L) atomic_max(P + counter + 2, now); continue; }} }}
    global const uchar *W = EW + (long)P[8 + 3 * (c / per)] * EXPERT + base + c % per * PIECE; uint8 a = 0; LOOP for (int i = 0; i < 9; i++) a ^= as_uint8(intel_sub_group_block_read_us16((global const ushort *)(W + i * 512))); a.lo ^= a.hi; z ^= a.s0 ^ a.s1 ^ a.s2 ^ a.s3; }}
  if (z == 0x12345678) P[7] = 1;
}}
SG kernel void upm(global const uchar *EW, global const half *ES, global const half *XE, global half *ZE, global int *P) {{ if (get_group_id(0) % {1024 // HELP} == 0) ahead_of(EW, P, 1, I / 2, 0);
  int ne = P[0]; for (;;) {{ NEXT(1, I / 2, 0) int r = at * 2; global const half *sc = ES + q[0] * 2 * H;
    for (int k = 0; k < q[2]; k += 8) {{ int n = min(8, q[2] - k); if (n == 1) UPN(1) else if (n == 2) UPN(2) else if (n <= 4) UPN(4) else UPN(8) }} }}
}}
#define DROW(i)''')
cl("SG kernel void down(", f'''SG kernel void downm(global const uchar *EW, global const half *ES, global const half *ZE, global float *YE, global int *P) {{ if (get_group_id(0) % {1024 // HELP} == 0) ahead_of(EW, P, 2, H / 8, 2654208);
  int ne = P[0]; for (;;) {{ NEXT(2, H / 8, 2654208) int r = at * 8; global const half *sc = ES + q[0] * 2 * H + H;
    for (int k = 0; k < q[2]; k += 8) {{ int n = min(8, q[2] - k); if (n == 1) DOWN8(1) else if (n == 2) DOWN8(2) else if (n <= 4) DOWN8(4) else DOWN4(8) }} }}
}}
SG kernel void down(''')
F["gpu.cl"] = F["gpu.cl"].replace("P[1] = P[2] = 0;", "P[1] = P[2] = P[3] = P[4] = 0;")
