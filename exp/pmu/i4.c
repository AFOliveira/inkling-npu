// INT8 rows [rows][cols] -> INT4 with fine scales, in the layout the kernel `rows4` reads: per 4 rows 4 x cols/2 bytes, then 4 x 3 x 16 fp16 scales.
// A scale covers 48 columns: lane l of the 16 lanes over 3 blocks of 256 columns. In a block the low nibbles hold the first 128 columns, the high ones the rest.
// Best of 12 scales by squared error, in INT8 steps x sc[row]
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
static uint16_t hf(float f) { return _cvtss_sh(f, 0); }
double i4rows(const int8_t *w, const float *sc, long rows, long cols, uint8_t *out) {
  double err = 0, tot = 0; long hb = cols / 2, blk = 4 * hb + 4 * 96;
#pragma omp parallel for reduction(+:err,tot) num_threads(12)
  for (long r = 0; r < rows; r++) { uint8_t *o = out + r / 4 * blk + (r & 3) * hb; uint16_t *s = (uint16_t *)(out + r / 4 * blk + 4 * hb) + (r & 3) * 48; memset(o, 0, hb); const int8_t *x = w + r * cols;
    for (int m = 0; m < 3; m++) for (int l = 0; l < 16; l++) { int c[48], n = 0, mx = 1; for (int b = 0; b < 3; b++) for (int k = 0; k < 8; k++) for (int h = 0; h < 2; h++) c[n++] = (m * 3 + b) * 256 + h * 128 + k * 16 + l;
        for (int i = 0; i < n; i++) { int a = abs(x[c[i]]); if (a > mx) mx = a; tot += x[c[i]] * x[c[i]]; }
        float best = 1e30f, bs = 1; for (int k = 0; k < 12; k++) { float z = mx / 7.5f * (1 - .05f * k), q = 1 / z, e = 0; for (int i = 0; i < n; i++) { float v = rintf(x[c[i]] * q); v = v < -8 ? -8 : v > 7 ? 7 : v; float d = v * z - x[c[i]]; e += d * d; } if (e < best) { best = e; bs = z; } }
        err += best; s[m * 16 + l] = hf(bs * sc[r] / 16.f); // the kernel multiplies nibbles by 16 (they sit in the high half of a byte)
        for (int i = 0; i < n; i++) { float v = rintf(x[c[i]] / bs); int q = v < -8 ? -8 : v > 7 ? 7 : (int)v; long at = c[i] / 256 * 128 + c[i] % 128; o[at] |= (q & 15) << (c[i] & 128 ? 4 : 0); } } }
  return err / tot; }
