# makes A_reh_<parts>: small kernels rehearsed while a big one runs. letters: q qkv, a attn1, o out4, r route, g second gates, t router, p pick | c act, m merge, e pre of the next visit, f its gates
import subprocess, sys
for parts in sys.argv[1:]:
    E = r'''
py("""fetch(1, 132, v, 0); each("rows4", (AW, XI, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 1, most=8)""", """fetch(1, 132, v, 0)
            PS = "%s"
            def re(name, args, gx, lx): add(name, args, gx, 0, lx, 1, 1, 1, 8)
            if "q" in PS: re("qkv", (Y, SK, FB, HB, Q, KR, VR, KC, VC, B, U, i(full), i(cap)), 64 * 16, 16)
            if "a" in PS and s.main is not None: s.L.g_use(s.big); re("attn1", (Q, KC, VC, B, SK, Y, O, U2, i(full), i(cap), loc(16 * 400)), 256, 256); s.L.g_use(s.main)
            if "o" in PS: add("out4_1", (AW, O, AY, U), 8 * 16, 0, 16, 1, 1, 1, 1)
            if "r" in PS: re("route", (HS, HN, FB, AY, AR, PART, X2, XE, GX, GS, U, blk, cfg, i(bound), i(loop), loc(18 * 16)), wide, wide)
            if "g" in PS and loop: re("gate_up", (HV, GX, GZ, i(3), i(1)), 8 * 16, 16); re("gate_norm", (FB, GX, XI2, X2, XE, i(3), i(1), i(full), loc(18 * 16)), wide, wide)
            if "t" in PS: re("router", (HV, X2, RO), 8 * 16, 16)
            if "p" in PS: re("pick", (RO, FB, ID, WT, P, U), 16, 16)
            each("rows4", (AW, XI, Y, U, i(multi)), 2144 * 16, 1, 16, 8, 1, most=8)""")
py("""            if v < 47: fetch(0, 34, v + 1, 0)
""", """            if v < 47:
                fetch(0, 34, v + 1, 0); l2 = LAYERS[v + 1]; f2, o2 = l2 %% 6 == 5, 18 <= v + 1 < 42; b2, c2 = plan[v + 1]
                if "c" in PS: re("act", (ZE, ZI), 8 * 16, 16)
                if "m" in PS: re("merge", (YE, WT, FB, MR, PART, HS, HN, U, i(v + 1), loc(18 * 16)), wide, wide)
                if "e" in PS: re("pre", (HN, s.FB[l2], XI, X, GX, GS, b2, c2, i(f2), i(o2), loc(18 * 16)), wide, wide)
                if "f" in PS and o2: re("gate_up", (past(s.HB[l2], (1240 * H + 16384) * 2), GX, GZ, i(0), i(3)), 8 * 16, 16); re("gate_norm", (s.FB[l2], GX, XI, X, XE, i(0), i(3), i(f2), loc(18 * 16)), wide, wide)
""")
py("""s.first = s.L.g_count(); s.vis = []""", """X2 = D(2, H, t=h2); XI2 = D(2, 2496, t=np.int8); s.U2 = s.buf((8,), np.int32); s.U2[:2] = 1, 20; U2 = a_(s.U2); s.first = s.L.g_count(); s.vis = []""")
''' % parts
    subprocess.run([".venv/bin/python", "exp/pmu/mk.py", "A_r5_" + parts, "A_s5"], input=E.encode(), check=True)
