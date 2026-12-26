# experts per visit on real text and the speed up/down reach with them. args: version tokens,..
from tokenizers import Tokenizer; e = load(args[0]); L = base.L; tk = Tokenizer.from_file("models/src/tokenizer.json"); q = tk.encode(open("cache/long.txt").read()[:9000]).ids; q2 = tk.encode(open("/usr/lib/python3.12/argparse.py").read()[4000:14000]).ids
for nm, q in (("text", q), ("code", q2)):
    for T in map(int, args[1].split(",")):
        e.reset(); e.prefill(q[:256]); c = np.zeros(48); up, dn, act, g1, g2 = [], [], [], [], []; R = 5; per = {1: [], 2: [], 4: [], 8: []}
        for r in range(R):
            t = q[256 + r * T:256 + r * T + T]; e.prof = 1; e.run(t); e.prof = 0; sp = L.g_spans(); k = [(sp[2 * i], sp[2 * i + 1], L.g_name(i).decode()) for i in range(e.first, e.end) if sp[2 * i]]
            u = [x for x in k if x[2] in ("up", "up1")]; a = [x for x in k if x[2] == "act"]; d = [x for x in k if x[2] in ("down", "down1")]
            up.append([x[1] - x[0] for x in u]); dn.append([x[1] - x[0] for x in d]); act.append([y[0] - x[1] for x, y in zip(u, d)])
            if r < 2:
                P = np.zeros(400 + 64, np.int32)
                for v in range(0, 48): e.run(t, v); e.copy(P.ctypes.data, e.PL, P.nbytes); c[v] += P[0] / 2; per[1].append(P[10:10 + 3 * P[0]:3].copy())
            e.commit(T)
        up, dn, act = (np.array(x, float).mean(0) / 1e3 for x in (up, dn, act)); n = c; cnt = np.concatenate(per[1])
        print(f"{nm} T={T}: {n.mean():.1f} experts per visit ({T*8/n.mean():.2f} tokens each; 1: {np.mean(cnt==1)*100:.0f}% 2: {np.mean(cnt==2)*100:.0f}% 3-4: {np.mean((cnt>2)&(cnt<5))*100:.0f}% 5+: {np.mean(cnt>4)*100:.0f}%)  up {up.mean():.0f} us {n.sum()*2.654208/up.sum():.1f}e3 MB/s, down {dn.mean():.0f} us {n.sum()*1.327104/dn.sum():.1f}, between them {act.mean():.1f} us; whole step x experts: {up.sum()/1e3:.1f}+{dn.sum()/1e3:.1f} ms", flush=True)
