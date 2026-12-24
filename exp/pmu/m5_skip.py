# what each kernel really costs in the chain: time with it minus time without it, alternated. args: version, batch sizes
e = load(args[0] if args else "src"); L = base.L; names = "pre rows8 rows16 qkv attn route router up down merge gate_down gate_up".split(); names += [n for n in (args[2].split(",") if len(args) > 2 else [])]
for T in map(int, (args[1] if len(args) > 1 else "1,8").split(",")):
    fill(e); k = 10 if T < 16 else 3; full = []; out = {}
    for n in names:
        a, b = [], []
        for i in range(k):
            t = pc(); e.run(ids[60:60 + T]); a.append(pc() - t); L.g_skip(n.encode(), e.first, e.end, 1); t = pc(); e.run(ids[60:60 + T]); b.append(pc() - t); L.g_skip(n.encode(), e.first, e.end, 0)
        full += a; out[n] = (np.median(a) - np.median(b)) * 1e3
    f = np.median(full) * 1e3; print(f"T={T}: {f:.1f} ms;", " ".join(f"{n} {v:.2f}" for n, v in sorted(out.items(), key=lambda x: -x[1])), f"| rest (pick, plan, start, finish, waiting) {f - sum(out.values()):.1f}")
print("clock", rd("/sys/class/drm/card1/gt/gt0/rps_act_freq_mhz"), "limits:", {os.path.basename(f)[16:]: rd(f) for f in glob.glob("/sys/class/drm/card1/gt/gt0/throttle_reason_*") if rd(f) == "1"})
