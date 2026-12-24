import numpy as np, collections
Z = np.load("exp/pmu/out/copy.npz"); names = [k[:-2] for k in Z.files if k.endswith(".p")]; K = 3
def finder(h):
    at = collections.defaultdict(list)
    for i in range(K, len(h)): at[tuple(h[i-K:i])].append(i)
    return at
def find(h, at, cap=64):
    """longest earlier occurrence of the end of h: (length of the match, where it goes on)"""
    best = (0, 0)
    for i in reversed(at.get(tuple(h[-K:]), [])[-16:]):
        if i >= len(h): continue
        m = K
        while m < cap and i - m > 0 and h[i - 1 - m] == h[-1 - m]: m += 1
        if m > best[0]: best = (m, i)
    return best
if __name__ == "__main__":
    bins = [(3,3),(4,4),(5,6),(7,9),(10,15),(16,31),(32,64)]; hit = collections.defaultdict(list)
    for k in names:
        p, a = Z[k + ".p"].tolist(), Z[k + ".a"].tolist(); h = list(p); at = finder(h); tot = collections.Counter()
        for j in range(len(a)):
            h.append(a[j]); at[tuple(h[-K:])].append(len(h))
            m, i = find(h[:], at); 
            if m and i < len(h):
                r = 0
                while r < 31 and j + 1 + r < len(a) and i + r < len(h) and h[i + r] == a[j + 1 + r]: r += 1
                b = next(b for b in bins if b[0] <= m <= b[1]); hit[b].append((r, min(31, len(a) - j - 1, len(h) - i))); tot["m>=10"] += m >= 10
        print(f"{k:9s} {len(a)} tokens, places with a match of 10 or more: {tot['m>=10']}")
    for b in bins:
        x = np.array(hit[b]); 
        if len(x): r = x[:, 0]; print(f"match {b}: {len(x)} places; next right {np.mean(r >= 1):.2f}, 3 right {np.mean(r >= 3):.2f}, 7 {np.mean(r >= 7):.2f}, 15 {np.mean(r >= 15):.2f}, 31 {np.mean(r >= 31):.2f}; mean run {r.mean():.1f}")
