# how many (token, choice) pairs the experts of a layer visit get, for batches of several sizes of real text. args: version tokens,.. position [every n-th visit 4]
exec(open("exp/pmu/p3_b512_lib.py").read()); e = load(args[0]); p = int(args[2]); K = int(args[3]) if len(args) > 3 else 4; at(e, p); P = np.zeros(8 + 3 * 128, np.int32)
for T in map(int, args[1].split(",")):
    C = []
    for v in range(1, 48, K): e.reset(); e.n = p; e.run(TX[p:p + T], v); e.copy(P.ctypes.data, e.spare[3], P.nbytes); C.append(np.sort(P[10:10 + 3 * P[0]:3].copy())); assert C[-1].sum() == T * 8
    ne = np.mean([len(c) for c in C]); a = np.concatenate(C); g = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512); print(f"T={T}: {ne:.0f} experts per visit; passes of 8 pairs {np.mean([(-(-c // 8)).sum() for c in C]):.0f}, of 16 {np.mean([(-(-c // 16)).sum() for c in C]):.0f}, at least {T}; the most popular {np.mean([c[-1] for c in C]):.0f} pairs", flush=True)
    print("   experts with up to n pairs, their share of all experts and of all pairs: " + "  ".join(f"{n}: {np.mean(a <= n) * 100:.0f}% {a[a <= n].sum() / a.sum() * 100:.0f}%" for n in g), flush=True)
np.save("exp/pmu/out/p3_b512_pairs.npy", np.array([np.pad(c, (128 - len(c), 0)) for c in C]))
