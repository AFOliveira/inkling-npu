# reads the text of p3_b512_lib.py to position `to` and writes the state there to exp/pmu/out/p3_b512_state_TO.bin (about 20 KB per token). args: version to [compare]: with a third argument compares with the file instead
exec(open("exp/pmu/p3_b512_lib.py").read()); import io; v, to = args[0], int(args[1]); e = load(v); own(e); f = f"exp/pmu/out/p3_b512_state_{to}.bin"; e.PF = max(e.PF, FAR); t = pc()
fs = [q for q in (int(x.split("_")[-1].split(".")[0]) for x in glob.glob("exp/pmu/out/p3_b512_state_*.bin")) if q < to] if len(args) < 3 else []; q = max(fs, default=0); e.reset(); e.fit(to + 1100)
if q:
    with open(f"exp/pmu/out/p3_b512_state_{q}.bin", "rb") as h: e.restore(h, q)
feed(e, to); dt = pc() - t; e.read = to; e.mark(); print(f"{v} read {q}..{to}: {dt:.1f} s, {(to - q) / dt:.0f} tokens per second", flush=True)
if len(args) < 3:
    with open(f, "wb") as h: e.save(h, to)
    print(f"{os.path.getsize(f) / 1e6:.0f} MB")
else:
    b = io.BytesIO(); e.save(b, to); a = np.frombuffer(b.getbuffer(), np.uint8); o = np.memmap(f, np.uint8, "r"); print("state identical to the file" if len(a) == len(o) and np.array_equal(a, o) else f"STATE DIFFERS: {len(a)} and {len(o)} bytes, {np.count_nonzero(a[:len(o)] != o[:len(a)])} not the same")
