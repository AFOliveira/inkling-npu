cl("(full ? i : 0) * H + s * 128); for (int k = 0; k < n; k++) a[k]", "(full ? i : 0) * H + s * 128); LOOP for (int k = 0; k < n; k++) a[k]")
cl("  float8 x = 0; for (int k = 0; k < n; k++) x += a[k]", "  float8 x = 0; LOOP for (int k = 0; k < n; k++) x += a[k]")
