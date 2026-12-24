# which buffers live in memory shared with the CPU. W: "kv" the caches, "all" every working buffer, "ring" also the convolution rings
if W == "kv": py("D(8, cap // 16, 2112, t=np.uint8), D(8, cap // 16, 2112, t=np.uint8);", "*(a_(s.buf((8, cap // 16, 2112), np.uint8)) for _ in 'kv'),;".replace(",;", ";"))
if W == "all": py("D = lambda *a, t=F: s.buf(a, t, False);", "D = lambda *a, t=F: s.buf(a, t).ctypes.data;")
