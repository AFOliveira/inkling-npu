# caches in ordinary memory with 2 MB pages, seen by the GPU through a buffer over it
py("        for v, l in enumerate(LAYERS):\n            full, bound", '''        import mmap; lib = ctypes.CDLL(None); lib.mmap.restype = ctypes.c_void_p; lib.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]; lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]; M2 = 1 << 21
        def huge(n):
            n = n + M2 - 1 & ~(M2 - 1); p = lib.mmap(None, n + M2, 3, 0x22, -1, 0); p = p + M2 - 1 & ~(M2 - 1); assert lib.madvise(p, n, ADVICE) == 0; ctypes.memset(p, 0, n); v = s.L.g_view(p, n, 0); assert v, s.L.g_msg().decode(); return ("m", v)
        for v, l in enumerate(LAYERS):
            full, bound'''.replace("ADVICE", str(ADV)))
py("D(8, cap // 16, 2112, t=np.uint8), D(8, cap // 16, 2112, t=np.uint8);", "huge(8 * (cap // 16) * 2112), huge(8 * (cap // 16) * 2112);")
