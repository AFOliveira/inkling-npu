# imitates g_where and g_at of the new gpu.c with g_skip, for the bench
if "PLACES" not in base.L.__dict__:
    PLACES = {}; L0 = base.L.L
    def g_where(c, lo, hi): PLACES[c] = [lo, hi, 0, L0.g_name(c)]
    def g_at(p):
        for c, w in PLACES.items():
            off = int(not w[0] <= p < w[1])
            if off != w[2]: L0.g_skip(w[3], c, c + 1, off); w[2] = off
    base.L.__dict__.update(g_where=g_where, g_at=g_at, PLACES=PLACES)
