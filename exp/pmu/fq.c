// rounds INT8 rows to INT4 with one scale per `group` columns (best of 12 scales by squared error) and writes them back on the INT8 grid
#include <math.h>
#include <stdint.h>
double fq(const int8_t *w, long rows, long cols, int group, int8_t *o) {
  double err = 0, tot = 0;
#pragma omp parallel for reduction(+:err,tot) num_threads(12)
  for (long r = 0; r < rows; r++) for (long g = 0; g < cols; g += group) {
    const int8_t *x = w + r * cols + g; int n = g + group > cols ? cols - g : group, m = 1; for (int i = 0; i < n; i++) { int a = x[i] < 0 ? -x[i] : x[i]; if (a > m) m = a; tot += x[i] * x[i]; }
    float best = 1e30f, bs = 1; for (int k = 0; k < 12; k++) { float s = m / 7.5f * (1 - .05f * k), q = 1 / s, e = 0; for (int i = 0; i < n; i++) { float v = rintf(x[i] * q); v = v < -8 ? -8 : v > 7 ? 7 : v; float d = v * s - x[i]; e += d * d; } if (e < best) { best = e; bs = s; } }
    err += best; for (int i = 0; i < n; i++) { float v = rintf(x[i] / bs); v = v < -8 ? -8 : v > 7 ? 7 : v; float y = rintf(v * bs); o[r * cols + g + i] = y < -128 ? -128 : y > 127 ? 127 : y; } }
  return err / tot; }
