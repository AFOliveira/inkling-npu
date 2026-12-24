# plan for large batches by counting instead of comparing all pairs; up to 256 tokens (two pairs per work-item)
cl("SG kernel void plan(", '''// the same for large batches by counting: the order of an expert's pairs is left to chance, which changes nothing (whole numbers, and every pair has its own output)
SG kernel void plan_many(global const int *ID, global int *P, global const int *U, local int *S) {      // S: 128 counts, 128 offsets, 2 x 8 sums
  int n = U[0] * 8, s = get_sub_group_id(), l = L, me = s * 16 + l, id[2], at[2]; if (s < 8) S[me] = 0; barrier(CLK_LOCAL_MEM_FENCE);
  for (int h = 0; h < 2; h++) { int j = me + h * (int)get_local_size(0); id[h] = j < n ? ID[j] : -1; if (j < n) at[h] = atomic_inc((local volatile int *)S + id[h]); } barrier(CLK_LOCAL_MEM_FENCE);
  int v = s < 8 ? S[me] : 0, a = sub_group_reduce_add(v), b = sub_group_reduce_add((int)(v > 0)); if (s < 8 && !l) { S[256 + s] = a; S[264 + s] = b; } barrier(CLK_LOCAL_MEM_FENCE);
  if (s < 8) { int o = sub_group_scan_exclusive_add(v), u = sub_group_scan_exclusive_add((int)(v > 0)), all = 0; for (int k = 0; k < 8; k++) { int y = S[264 + k]; all += y; if (k < s) { o += S[256 + k]; u += y; } }
    S[128 + me] = o; if (v) { P[8 + 3 * u] = me; P[9 + 3 * u] = o; P[10 + 3 * u] = v; } if (!me) { P[0] = all; P[1] = P[2] = 0; } }
  barrier(CLK_LOCAL_MEM_FENCE); for (int h = 0; h < 2; h++) if (id[h] >= 0) P[400 + S[128 + id[h]] + at[h]] = me + h * (int)get_local_size(0);
}
SG kernel void plan(''')
py('add("plan", (ID, P, U, loc(4)), 512, 0, 512, lo=9, hi=64); add("plan", (ID, P, U, loc(4)), 1024, 0, 1024, lo=65)', 'add("plan_many", (ID, P, U, loc(272)), 512, 0, 512, lo=9, hi=64); add("plan_many", (ID, P, U, loc(272)), 1024, 0, 1024, lo=65)')
if globals().get("BIGGER"): py("MT, RR, WIN, MOST = 128, 256, 1152, 32", "MT, RR, WIN, MOST = 256, 512, 1280, 32")
