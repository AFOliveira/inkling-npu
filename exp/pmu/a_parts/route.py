cl("for (int k = 0; k < 4; k++) part += RF8(FB + ATTN_CONV", "LOOP for (int k = 0; k < 4; k++) part += RF8(FB + ATTN_CONV")
cl("  float8 q = RF8(FB + MLP_Q + s * 128); for (int k = 0; k < n; k++)", "  float8 q = RF8(FB + MLP_Q + s * 128); LOOP for (int k = 0; k < n; k++)")
cl("  x = a[n] * pn * part; for (int k = 0; k < n; k++)", "  x = a[n] * pn * part; LOOP for (int k = 0; k < n; k++)")
