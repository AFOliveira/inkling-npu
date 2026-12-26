# from C_k: requests into the GPU cache only (no registers): MODE 1 this step's values, 2 also the next step's keys, 3 only the next keys and values
MODE = int(os.environ["MODE"])
cl("#define PSTEP 2176", """enum LSC_LDCC { LSC_L1UC_L3C = 2 };
void __builtin_IB_lsc_prefetch_global_uint(const global uint *p, int o, enum LSC_LDCC c);
#define PF(p) __builtin_IB_lsc_prefetch_global_uint((global const uint *)(p) + l * 16, 0, LSC_L1UC_L3C);
#define PFV(at, TH) if (TH == 8) { ALL(m, 2) { int x = (at) + (m * 4 + (l >> 2)) * 16; if (x <= last) __builtin_IB_lsc_prefetch_global_uint((global const uint *)(V0 + x % (cap / 16) * KVB + s * 256) + (l & 3) * 16, 0, LSC_L1UC_L3C); } } else { ALL(m, 2) { int x = (at) + (m * 2 + (l >> 3)) * 16; if (x <= last) __builtin_IB_lsc_prefetch_global_uint((global const uint *)(V0 + x % (cap / 16) * KVB + s * 512) + (l & 7) * 16, 0, LSC_L1UC_L3C); } }
#define PFK(d_) if ((d_) <= last) { global const uchar *k_ = K0 + (d_) % (cap / 16) * KVB; PF(k_) PF(k_ + 1024) }
#define PSTEP 2176""")
new = {1: "PFV(b, TH)", 2: "PFV(b, TH) PFK(d + TH * 16)", 3: "PFK(d + TH * 16) PFV(b + TH * 16, TH)"}[MODE]
cl("UV##TH v[TH]; \\\n", "UV##TH v[TH]; " + new + " \\\n")
