# edits for mk.py: `experts1` loses its time at the start, where threads change to their second piece, and at the end, not in between (exp/pmu/p_1_few_prof.py, p_1_few_pat.py).
# OWN: pieces a thread takes by its number before it asks the counter, TH: threads
import os; OWN, TH = int(os.environ.get("OWN", "2")), int(os.environ.get("TH", "1024"))
s = F["gpu.cl"]; i = s.index("SG kernel void experts1("); j = s.index("// before the first visit: no activations and no flags", i); s = s[:i] + r'''// Its pieces are numbered through, first `up`, then `down`. A thread takes the first OWN by its own number: 1,024 threads asking one counter at the same moment take 10 us. The weights of the next step are
// asked for before the current ones are used, also from one piece to the next, and a piece's scales with its first weights: otherwise the memory runs dry whenever all threads change pieces together
#define OWN ''' + str(OWN) + r'''
#define TH1 ''' + str(TH) + r'''
#define ASK(p) for (int i = 0; i < 4; i++) v[i] = RU2((p) + i * 128);
#define PLACE(c) { int d = (c) >= 4 * I, j = d ? (c) - 4 * I : (c), e = d ? j / (H / 8) : j / (I / 2); p = EW + (long)sub_group_broadcast(ids, e) * EXPERT + (d ? 2654208 + (j - e * (H / 8)) * PIECE : (j - e * (I / 2)) * PIECE); }
#define FOLLOW { nx = n < OWN ? me + n * TH1 : claim(P + 1); n++; if (nx < 4 * I + H) { PLACE(nx) ASK(p) } }
#define STEP1(b, XIN, THEN, ADD) { uint2 u[4], w[4]; for (int i = 0; i < 4; i++) u[i] = v[i]; XIN THEN UNPACK(4) ADD }
#define XUP(b) uint4 x[1] = {RU4(XE + (b) * 256)};
#define XDN(b) BYTES(y, b) uint2 x[1] = {yb};
SG kernel void experts1(global const uchar *EW, global const half *ES, global const char *XE, global half *ZE, global half *ZN, global float *YE, global int *P) {
  int me = get_group_id(0), c = me, n = 1, nx; uint ids = intel_sub_group_block_read((global const uint *)(P + 32)); float z = RF1(XE + H) / 16; global const uchar *p; uint2 v[4]; PLACE(c) ASK(p)
  LOOP for (; c < 4 * I; c = nx) { int e = c / (I / 2), r = (c - e * (I / 2)) * 2, a[4][1]; global const half *sc = ES + sub_group_broadcast(ids, e) * 2 * H + r; half2 s0 = as_half2(*(global const uint *)sc), s1 = as_half2(*(global const uint *)(sc + I)); ZERO(4, 1)
    LOOP for (int b = 0; b < 8; b++) STEP1(b, XUP(b), p += 512; ASK(p), DOTS(4, 0, 1)) STEP1(8, XUP(8), FOLLOW, DOTS(4, 0, 1))
    for (int i = 0; i < 2; i++) { float ga = sub_group_reduce_add(convert_float(a[i][0]) * z) * convert_float(i ? s0.y : s0.x), up = sub_group_reduce_add(convert_float(a[2 + i][0]) * z) * convert_float(i ? s1.y : s1.x); if (!L) ZE[e * I + ZAT(r + i)] = ACT(ga, up); } if (!L) CLEAR(e) }
  LOOP for (; c < 4 * I + H; c = nx) { int j = c - 4 * I, e = j / (H / 8), r = (j - e * (H / 8)) * 8, id = sub_group_broadcast(ids, e), a[8][1]; uint4 s = vload4(0, (global const uint *)(ES + id * 2 * H + H + r)); global const half *Z = ZE + e * I; ushort top = complete(EW, ES, XE, ZE, P, id, e); SCALES ZERO(8, 1)
    LOOP for (int k = 0; k < 8; k++) STEP1(k, XDN(k), p += 512; ASK(p), DOTD(8, 0, 1)) STEP1(8, XDN(8), FOLLOW, DOTD(8, 0, 1))
    for (int i = 0; i < 8; i++) { half2 t = as_half2(i < 2 ? s.x : i < 4 ? s.y : i < 6 ? s.z : s.w); float o = sub_group_reduce_add(convert_float(a[i][0]) * b) * convert_float(i & 1 ? t.y : t.x); if (!L) YE[e * H + r + i] = o; } }
}
''' + s[j:]; F["gpu.cl"] = s
cl("P[0] = 8; P[1] = 0; P[2] = THREADS; for (int k = 0; k < 8; k++) {", f"P[0] = 8; P[1] = {OWN * TH}; for (int k = 0; k < 8; k++) {{ P[32 + k] = ex[k];")
if TH != 1024: py('add("experts1", (EV, ES, XE, *two_, YE, P), 1024 * 16', f'add("experts1", (EV, ES, XE, *two_, YE, P), {TH} * 16')
