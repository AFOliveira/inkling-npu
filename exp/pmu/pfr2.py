g = F["gpu.py"]
# 1. what each visit reads, known in advance
a = "        for v, l in enumerate(LAYERS):\n"; assert g.count(a) == 1
g = g.replace(a, '''        plan, bl = [], []
        for v, l in enumerate(LAYERS):
            sr = v
            if v == 6: first = list(bl)
            if v in (18, 30): bk = (bl[2], v); sr, bl = 6, list(first)
            plan.append((I4(*bl), I4(len(bl), sr, *(bk if 18 <= v < 42 else (0, 0)))))
            if l % 6 == 0: bl.append(sr)
''' + a)
if NEXT:
    a = 'if s.draft_table:'; n = g.index("[(add(\"up\", (W,"); nx = "v + 1 < 48 and add('fetch', (HN, s.FB[LAYERS[v + 1]], HB, KC, VC, U, *plan[v + 1], i(cap), i(0), P), 34 * 16, 1, 16); "
    g = g[:n] + nx + g[n:]; b = "1024 * 16, 0, 16, lo=a, hi=b), add(\"down\""; assert g.count(b) == 1; g = g.replace(b, "1024 * 16, 0, 16, lo=a, hi=b, par=int(v + 1 < 48)), add(\"down\"")
F["gpu.py"] = g
