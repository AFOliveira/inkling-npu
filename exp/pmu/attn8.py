# attention kernel for T >= 5: from the big program (512 threads, 256 registers), 16 or 8 threads per head
if K == "big16": py('for n, a, b in ((16, 1, 4), (8, 5, MT))]', 'for n, a, b in ((16, 1, 4), (8, 5, 8))]; s.L.g_use(s.big); add("attn", (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap), loc(16 * 400)), 16 * 16, 8, 16 * 16, lo=9); s.L.g_use(s.main)')
if K == "big8": py('for n, a, b in ((16, 1, 4), (8, 5, MT))]', 'for n, a, b in ((16, 1, 4), (8, 5, 8))]; s.L.g_use(s.big); add("attn8", (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap), loc(8 * 400)), 8 * 16, 8, 8 * 16, lo=9); s.L.g_use(s.main)')
if K == "all16": py('for n, a, b in ((16, 1, 4), (8, 5, MT))]', 'for n, a, b in ((16, 1, MT),)]')
if K == "big8a": py('for n, a, b in ((16, 1, 4), (8, 5, MT))]', 'for n, a, b in ((16, 1, 4),)]; s.L.g_use(s.big); add("attn8", (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap), loc(8 * 400)), 8 * 16, 8, 8 * 16, lo=5); s.L.g_use(s.main)')
if "big" in K:
    c = F["gpu.cl"]; i = c.index("// one token, one key head, its three query heads."); j = c.index("ATTN(attn8, 8)\n") + 15
    F["gpu.cl"] = c[:i] + "#endif\n" + c[i:j] + "#ifndef BIG\n" + c[j:]
if K == "mixbig": py('[add("attn" if n == 16 else "attn8", (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap), loc(n * 400)), n * 16, 8, n * 16, lo=a, hi=b) for n, a, b in ((16, 1, 4), (8, 5, MT))]', '[(s.L.g_use(p), add(k, (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap), loc(n * 400)), n * 16, 8, n * 16, lo=a, hi=b)) for p, k, n, a, b in ((s.main, "attn", 16, 1, 8), (s.big, "attn8", 8, 9, MT))]; s.L.g_use(s.main)'); cl("ATTN(attn, 16)\nATTN(attn8, 8)\n", "#ifdef BIG\nATTN(attn8, 8)\n#else\nATTN(attn, 16)\n#endif\n")
