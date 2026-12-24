# fetch brings the newest NP x 64 positions of the keys and values into the cache, not the first 256
a = "global const uchar *p = (global const uchar *)(j & 8 ? VC : KC) + (h * (cap / 16) + b * 4) * KVB; if (b * 64 < min(q, 256)) z = ahead(p, 8);"
cl(a, "nb = cap / 16, k = (max(0, U[1] - 1023) / 64 + b) * 4; if (k * 16 < q) z = ahead((global const uchar *)(j & 8 ? VC : KC) + (h * nb + min(k % nb, nb - 4)) * KVB, 8);      /* the sliding window: 2.1 MB */")
F["gpu.cl"] = F["gpu.cl"].replace("b = j >> 4; nb = cap", "b = j >> 4, nb = cap")
py("fetch(1, 132, v, 0);", f"fetch(1, {4 + 16 * NP}, v, 0);")
