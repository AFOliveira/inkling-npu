# many kernels in one submission, each on fresh weights: cost per kernel against its number of rows; then the same with other ways of handing out the work
import ctypes, re; L = base.L; H = 2304; e = load("src"); fill(e); src0 = open("src/gpu.cl").read()
extra = r'''
#define BODY(R0) { global const uchar *W = W0 + (long)(R0) * H; float a[4] = {0,0,0,0}; for (int c = 0; c < H; c += 128) { half8 x = RH8(X + c); for (int r = 0; r < 4; r++) { half8 w = convert_half8(as_char8(intel_sub_group_block_read_uc8(W + r * H + c))); a[r] = MAD8(w, x, a[r]); } } \
  for (int r = 0; r < 4; r++) { float v = sub_group_reduce_add(a[r]); if (!L) Y[(R0) - base + r] = v; } }
SG kernel void t_static(global const uchar *W0, global const half *X, global float *Y, int base, int rows) { int r = base + get_group_id(0) * 4; BODY(r) }
SG kernel void t_stride(global const uchar *W0, global const half *X, global float *Y, int base, int rows) { int g = get_group_id(0), n = rows / 4, k = g * 67 % n; int r = base + k * 4; BODY(r) }
SG kernel void t_loop(global const uchar *W0, global const half *X, global float *Y, int base, int rows) { for (int r = get_group_id(0) * 4; r < rows; r += get_num_groups(0) * 4) { int q = base + r; BODY(q) } }
#define BODYW(R0) { global const uchar *W = W0 + (long)(R0) * H; float a[4] = {0,0,0,0}; half8 x[18]; for (int k = 0; k < 18; k++) x[k] = RH8(X + k * 128); for (int r = 0; r < 4; r++) { for (int k = 0; k < 16; k += 4) { uint8 u = intel_sub_group_block_read8((global const uint *)(W + r * H + k * 128)); \
   half8 w; } } }
SG kernel void t_touch(global const uchar *W0, global const half *X, global float *Y, int base, int rows) { global const uchar *W = W0 + (long)base * H + (long)get_global_id(0) * 4096; if (W < W0 + (long)(base + rows) * H) if (W[0] == 77) Y[0] = 1; }
'''
extra = re.sub(r"#define BODYW.*?\n.*?\n", "", extra); o = b"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=64 -DRR=128 -DFLOOR=8192"; r = L.g_program((src0 + extra).encode(), o, f"exp/pmu/out/m2_{hashlib.sha1(extra.encode()).hexdigest()[:8]}.bin".encode()); e.ok(r)
def add(name, args, gx, gy, lx, per=1, par=0, lo=1, hi=64):
    args = [x if isinstance(x, tuple) else ("p", x) for x in args]; v = np.array([x[1] for x in args], np.uint64); return e.ok(L.g_add(name.encode(), "".join(x[0] for x in args).encode(), v.ctypes.data, gx, gy, lx, per, par, lo, hi))
Y = L.g_alloc(1 << 20, 0); XD = L.g_alloc(4 * H * 64, 0); N = 20
def chain(name, rows, groups=None, touch=0, offs=0, W=None):
    k0 = None
    for i in range(N):
        b = (i * 8704 + offs) % 180000
        if touch: k = add("t_touch", (base.WU, XD, Y, ("i", b), ("i", rows)), (rows * H + 4095) // 4096 + 15 & ~15, 1, 16); k0 = k if k0 is None else k0
        k = add(name, (W or base.WU, XD, Y, ("i", b), ("i", rows)), (groups or rows // 4) * 16, 1, 16); k0 = k if k0 is None else k0
    t = []
    for _ in range(12): a = pc(); L.g_run(k0, k + 1, 1, 0); t.append(pc() - a)
    return np.median(t) * 1e6 / N

for R in (1152, 2304, 4608, 8576): print(f"{R} rows ({R*H/1e6:.1f} MB) per kernel, 20 in a chain, GB/s per layer:", " ".join(f"{l}:{np.mean([R*H/chain('t_static', R, W=base.EW[l])/1e3 for _ in range(2)]):.0f}" for l in (0, 2, 3, 4, 5, 8, 14, 20, 23, 1)))
[L.g_free(p) for p in (Y, XD)]
