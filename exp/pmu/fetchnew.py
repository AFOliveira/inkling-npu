a = "global const uchar *p = (global const uchar *)(j & 8 ? VC : KC) + (h * (cap / 16) + b * 4) * KVB; if (b * 64 < min(q, 256)) z = ahead(p, 8);"
if NP: cl(a, "int k = (max(0, q - 1 - 64 * " + str(NP - 1) + ") / 64 + b) * 4, nb = cap / 16; if (k * 16 < q && b < " + str(NP) + ") z = ahead((global const uchar *)(j & 8 ? VC : KC) + (h * nb + min(k % nb, nb - 4)) * KVB, 8);      /* the newest positions */")
py("fetch(1, 132, v, 0);", f"fetch(1, {4 + 16 * NP}, v, 0);")
