# g_where / g_at of the changed gpu.c, with a library of its own and a kernel that notes who ran
import ctypes; G = ctypes.CDLL("exp/pmu/out/libgpu_c.so"); G.g_msg.restype = ctypes.c_char_p; G.g_alloc.restype = ctypes.c_void_p; G.g_alloc.argtypes = [ctypes.c_size_t, ctypes.c_int]; G.g_add.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p] + [ctypes.c_long] * 3 + [ctypes.c_int] * 4; G.g_spans.restype = ctypes.POINTER(ctypes.c_uint64)
assert G.g_init(b"kernel void note(global int *n, int i) { n[i]++; }", b"-cl-std=CL3.0", b"exp/pmu/out/where.bin") >= 0, G.g_msg(); p = G.g_alloc(4096, 1); n = np.ctypeslib.as_array((ctypes.c_int32 * 8).from_address(p)); n[:] = 0
for i, (lo, hi) in enumerate(((1, 256), (1, 4), (1, 4), (5, 256), (5, 256))): v = np.array([p, i], np.int64); assert G.g_add(b"note", b"pi", v.ctypes.data, 1, 1, 1, 1, 0, lo, hi) == i, G.g_msg()
G.g_where(1, 0, 1000); G.g_where(2, 1000, 1 << 30); G.g_where(3, 0, 2000); G.g_where(4, 2000, 1 << 30); bad = 0
for T, at, want in ((1, 0, [1, 1, 0, 0, 0]), (4, 999, [1, 1, 0, 0, 0]), (4, 1000, [1, 0, 1, 0, 0]), (8, 1500, [1, 0, 0, 1, 0]), (8, 2000, [1, 0, 0, 0, 1]), (1, 130000, [1, 0, 1, 0, 0])):
    for prof in (0, 1): n[:] = 0; G.g_at(at); t = G.g_submit(0, 5, T, prof); G.g_at(0); G.g_wait(t); got = n[:5].tolist(); sp = [int(G.g_spans()[2 * i] > 0) for i in range(5)] if prof else want; ok = got == want and sp == want; bad += not ok; ok or print("WRONG", T, at, got, sp)
print("g_where and g_at:", "all right" if not bad else f"{bad} wrong")
