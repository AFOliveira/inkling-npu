# plan(): groups the (token, choice) pairs by expert by counting, 16 pairs per thread, instead of one thread looping
c = F["gpu.cl"]; i = c.index("kernel __attribute__((reqd_work_group_size(1, 1, 1))) void plan("); j = c.index("inline int claim(")
F["gpu.cl"] = c[:i] + r'''SG kernel void plan(global const int *ID, global int *P, global const int *U, local volatile uint *seen) {
  int n = U[0] * 8, s = get_sub_group_id(), me = s * 16 + L; if (!s && L < 4) seen[L] = 0; barrier(CLK_LOCAL_MEM_FENCE);
  int id = me < n ? ID[me] : 999, below = 0, same = 0, before = 0; if (me < n) atomic_or(seen + (id >> 5), 1u << (id & 31)); barrier(CLK_LOCAL_MEM_FENCE);
  LOOP for (int b = 0; b < n; b += 16) { int v = as_int(intel_sub_group_block_read((global const uint *)(ID + b))); if (b + 16 > n) v = b + L < n ? v : 1000;
    LOOP for (int o = 0; o < 16; o++) { int w = sub_group_broadcast(v, o); below -= -(w < id); int q = w == id; same += q; before += q & (b + o < me); } }
  int u = 0, all = 0; for (int k = 0; k < 4; k++) { uint m = seen[k]; all += popcount(m); u += popcount(k < id >> 5 ? m : k == id >> 5 ? m & ((1u << (id & 31)) - 1) : 0u); }
  if (me < n) { P[400 + below + before] = me; if (!before) { P[8 + 3 * u] = id; P[9 + 3 * u] = below; P[10 + 3 * u] = same; } } if (!me) { P[0] = all; P[1] = P[2] = 0; }
}
''' + c[j:]
F["gpu.cl"] = F["gpu.cl"].replace("below -= -(w < id);", "below += w < id;")
if ONE: py('add("plan", (ID, P, U, loc(128)), 1, 0, 1, lo=2)', 'add("plan", (ID, P, U, loc(4)), 64, 0, 64, lo=2, hi=8); add("plan", (ID, P, U, loc(4)), 512, 0, 512, lo=9)')
