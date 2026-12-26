"""counters of the memory controllers through perf_event_open, for the whole machine. m = MC(); a = m.read(); ...; m.rate(a, m.read()) -> per second"""
import ctypes, os, struct, time
D = "/sys/bus/event_source/devices/"; libc = ctypes.CDLL(None, use_errno=True)
EV = dict(cas_rd=0x22, cas_wr=0x23, act_rd=0x24, act=0x26, miss=0x27)            # commands: read, write, activate for a read, activate, precharge because another row of the bank is open
class MC:
    def __init__(s, ev=EV):
        s.fd = []
        for box in ("uncore_imc_0", "uncore_imc_1"):
            t = int(open(D + box + "/type").read()); cpu = int(open(D + box + "/cpumask").read().split(",")[0].split("-")[0])
            for k, c in ev.items():
                a = ctypes.create_string_buffer(struct.pack("IIQQQQQ", t, 128, c, 0, 0, 3, 0) + bytes(128 - 48), 128); fd = libc.syscall(298, a, -1, cpu, -1, 0)
                if fd < 0: raise OSError(ctypes.get_errno(), f"perf_event_open {box} {k}")
                s.fd.append((k, fd))
    def read(s):
        r = {"t": time.perf_counter()}
        for k, fd in s.fd: v, on, run = struct.unpack("QQQ", os.read(fd, 24)); r[k] = r.get(k, 0) + (v * on / run if run else 0)      # scaled if the counters had to take turns
        return r
    def rate(s, a, b): d = b["t"] - a["t"]; return {k: (b[k] - a[k]) / d for k in a if k != "t"} | {"s": d}
    def close(s): [os.close(f) for _, f in s.fd]
if __name__ == "__main__":
    m = MC(); a = m.read(); time.sleep(1); r = m.rate(a, m.read()); print({k: f"{v:.3g}" for k, v in r.items()}, f"{(r['cas_rd'] + r['cas_wr']) * 64 / 1e9:.1f} GB/s, {(r['cas_rd'] + r['cas_wr']) / r['act']:.2f} accesses per activation")
