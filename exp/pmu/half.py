# decode and read in two halves, as the byte version did; same order of additions
a = F["gpu.cl"].index("#define ROWS4(N, CV)"); b = F["gpu.cl"].index("#define BATCHES", a); c = F["gpu.cl"][a:b]
i = c.index("half8 lo[4], hi[4];"); j = c.index("} } } \\\n", i)
new = '''half8 w[4]; for (int r = 0; r < 4; r++) u[r] = RW4(WAT); \\
      for (int r = 0; r < 4; r++) w[r] = (half8)(NIBZ(u[r] << (ushort4)6, z[r]), NIBZ(u[r] << (ushort4)2, z[r])); for (int j = 0; j < N; j++) { half8 x = RH8(x0 + (t + j) * cols + c); for (int r = 0; r < 4; r++) a[r][j] = chain(w[r], x, a[r][j]); } \\
      for (int r = 0; r < 4; r++) w[r] = (half8)(NIBZ(u[r] >> (ushort4)2, z[r]), NIBZ(u[r] >> (ushort4)6, z[r])); for (int j = 0; j < N; j++) { half8 x = RH8(x0 + (t + j) * cols + c + 128); for (int r = 0; r < 4; r++) a[r][j] = chain(w[r], x, a[r][j]); '''
F["gpu.cl"] = F["gpu.cl"][:a] + c[:i] + new + c[j:] + F["gpu.cl"][b:]
