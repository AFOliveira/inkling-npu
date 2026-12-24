# many tokens: 8 threads per head instead of 16, so that all groups fit into the local memory at once
py('add("attn", (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap), loc(16 * 400)), 256, 8, 256)', '[add("attn", (Q, KC, VC, B, SK, Y, O, U, i(full), i(cap), loc(n * 400)), n * 16, 8, n * 16, lo=a, hi=b) for n, a, b in ((16, 1, 4), (8, 5, MT))]')
