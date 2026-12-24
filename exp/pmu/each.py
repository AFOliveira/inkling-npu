# one kernel per batch size for the attention matrices (and the output layer), instead of one with all cases
SZ = ((1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (6, 5, 6), (8, 7, 8))
c = F["gpu.cl"]
cl("ROWS8K(rows8, float, )\nROWS8K(logits, half, convert_half)", '''ROWS8K(rows8, float, )
ROWS8K(logits, half, convert_half)
// the same for one batch size only: small, and without the largest case's need for registers
#define ROWS8N(name, TY, CV, N, A, B) SG kernel void name##N(global const uchar *W0, global const float *sc0, global const half *X, global TY *Y, global const int *U, int cols, int step, int multi, int skip, int from) { \\
  int row = from + get_group_id(0) * 4, t = 0; global const uchar *W = W0 + skip + (long)row * cols; global const float *s0 = sc0 + row; global const half *x0 = X + U[3] * H + (multi && row >= R_K ? (row >= R_V ? 2 : 1) * MT * H : 0); ROWS8(N, A, B, CV) }
#define ROWS8S(name, TY, CV) ROWS8N(name, TY, CV, 1, 1, ) ROWS8N(name, TY, CV, 2, 2, ) ROWS8N(name, TY, CV, 3, 3, ) ROWS8N(name, TY, CV, 4, 4, ) ROWS8N(name, TY, CV, 6, 3, { X4(3, 3) }) ROWS8N(name, TY, CV, 8, 4, { X4(4, 4) })
ROWS8S(rows8_, float, )
ROWS8S(logits_, half, convert_half)''')
cl("// fp16 rows: sink scores (24)", '''#define ROWS4N(N, RN, A, B, B2) SG kernel void rows4_##N(global const uchar *W0, global const half *X, global float *Y, global const int *U, int multi) { \\
  int g = get_group_id(0), row = g * 4, t = 0; global const uchar *W = W0 + (long)g * 4992; global const half *sc = (global const half *)(W + 4 * I), *x0 = X + (multi && row >= R_K ? MT * H : 0); ROWS4(N, RN, A, B, B2) }
ROWS4N(1, 4, 1, , ) ROWS4N(2, 4, 2, , ) ROWS4N(3, 4, 3, , ) ROWS4N(4, 4, 4, , ) ROWS4N(6, 2, 3, { X4S(2, 3, 3, c) }, { X4S(2, 3, 3, c + 128) }) ROWS4N(8, 2, 4, { X4S(2, 4, 4, c) }, { X4S(2, 4, 4, c + 128) })
// fp16 rows: sink scores (24)''')
py("        def fetch(what, n, v, par)", "        def fetch(what, n, v, par)") if 0 else None
py("        i = lambda x: (\"i\", int(x) % (1 << 64)); loc", '''        def each(name, *a, **k):                                             # one kernel per batch size up to 8
            for n, lo, hi in ((1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (6, 5, 6), (8, 7, 8)): add(f"{name}_{n}", *a, **k, lo=lo, hi=hi)
            return add(name, *a, **k, lo=9)
        s.each = each; i = lambda x: ("i", int(x) % (1 << 64)); loc''')
py('add("rows4", (AW,', 'each("rows4", (AW,'); py('add("rows8", (AW, AS, X', 'each("rows8", (AW, AS, X'); py('add("rows8", (AW, AS + 8576 * 4', 'each("rows8", (AW, AS + 8576 * 4')
if LOG: py('s.out = s.add("logits", (', 's.out = s.L.g_count(); s.each("logits", ('); py("s.L.g_submit(s.out, s.out + 1, n, s.prof)", "s.L.g_submit(s.out, s.out + 7, n, s.prof)")
