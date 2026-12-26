i = F["gpu.cl"].index("// weighted sum of each token's experts, short convolution, new state"); j = F["gpu.cl"].index("// what the draft model and the output layer read")
F["gpu.cl"] = F["gpu.cl"][:i] + """// weighted sum of each token's experts, short convolution over this token and the 3 before it (from this batch or from the ring), new state
SG kernel void merge(global const float *YE, global const float *WT, global const float *FB, global half *MR, global const float *PART, global float *HS, global float *HN, global const int *U, int out, local float *S) {
  int t = get_group_id(1), s = get_sub_group_id(), pos = U[1]; global half *R = MR + s * 128; float8 y = 0;
  LOOP for (int j = 0; j < 4; j++) { float8 z = 0; int u = (t - j) * 8;
    if (u >= 0) { LOOP for (int k = u; k < u + 8; k += 4) { float8 h[4]; for (int i = 0; i < 4; i++) h[i] = RF8(YE + (k + i) * H + s * 128); for (int i = 0; i < 4; i++) z += WT[k + i] * h[i]; } } else if (pos + t >= j) z = F8(RH8(R + ((pos + t - j) & (RR - 1)) * H));
    half8 r = convert_half8(z); float8 p = RF8(FB + MLP_CONV + j * H + s * 128); if (!j) { WH8(R + ((pos + t) & (RR - 1)) * H, r); y = z + z * p; } else y += p * F8(r); }
  y = y * 0.4472135955f + RF8(PART + t * H + s * 128); WF8(HS + ST(out), y); WF8(HN + ST(out), y * inv(total(S, sub_group_reduce_add(sum8(y * y)))));
}
""" + F["gpu.cl"][j:]
