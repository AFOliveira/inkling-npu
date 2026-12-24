# all key and value caches in one allocation, so that it can use large pages
py("KC, VC = D(RR, 1024, t=h2), D(RR, 1024, t=h2), D(RR, H, t=h2), D(RR, H, t=h2), D(8, cap, 128, t=h2), D(8, cap, 128, t=h2);", "KC, VC = D(RR, 1024, t=h2), D(RR, 1024, t=h2), D(RR, H, t=h2), D(RR, H, t=h2), room.pop(), room.pop();")
py("        ahead = {}; plan, bl = [], []" if "ahead = {}; plan" in F["gpu.py"] else "        plan, bl = [], []", '''        caps = [(s.PF + 1 if l % 6 == 5 else s.win) * 2048 for l in LAYERS for _ in "kv"]; at = D(sum(caps) + (1 << 21), t=np.uint8); at = at + (1 << 21) - 1 & ~((1 << 21) - 1); room = [at + int(x) for x in np.cumsum([0, *caps[:-1]])][::-1]      # all caches in one piece: large pages
        plan, bl = [], []''')
