# bytes of experts read per step for the batches of e_long.py: what 1/16 of the work means
e = load("E_count")
for T in (1, 4, 8):
    fill(e, 40); q = (ids * 3)[60:60 + T]; n = []
    for v in range(48): e.run(q, v); a = np.zeros(1, np.int32); e.copy(a.ctypes.data, e.PL, 4); n.append(int(a[0]))
    print(f"T={T}: {np.mean(n):.1f} experts per visit, {sum(n)*3981312/1e6:.0f} MB per step, 1/16 = {sum(n)*3981312/16e6:.0f} MB")
