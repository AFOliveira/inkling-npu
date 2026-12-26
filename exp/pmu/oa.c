// The GPU's own counters for the bench: collects the periodic reports of one counter set (i915 perf) and turns them into one value per counter and interval.
// gcc -O2 -shared -fPIC -Iexp/pmu/igt -I/usr/include/drm -o exp/pmu/out/oa3.so exp/pmu/oa.c exp/pmu/root/usr/lib/x86_64-linux-gnu/libi915_perf.so.1.5 -Wl,-rpath,$PWD/exp/pmu/root/usr/lib/x86_64-linux-gnu
// needs: sysctl dev.i915.perf_stream_paranoid=0 (and dev.i915.oa_max_sample_rate above 100000 for intervals under 13 us)
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <drm/i915_drm.h>
#include "perf.h"
#include "perf_data.h"
static struct intel_perf *P; static struct intel_perf_metric_set *M; static int drm = -1, fd = -1; static unsigned char *buf; static size_t len, cap; static long lost;
static struct intel_perf_metric_set *find(const char *n) { struct intel_perf_metric_set *m; igt_list_for_each_entry(m, &P->metric_sets, link) if (!strcmp(m->symbol_name, n)) return m; return 0; }
int oa_init(const char *node) { if (P) return 0; if ((drm = open(node, O_RDWR | O_CLOEXEC)) < 0) return -errno; if (!(P = intel_perf_for_fd(drm, 0))) return -1; intel_perf_load_perf_configs(P, drm); return 0; }
// interval: 2^(exponent + 1) ticks of the OA clock
int oa_open(const char *set, int exponent) {
  if (fd >= 0) close(fd); fd = -1; if (!(M = find(set))) return -2; if (!M->perf_oa_metrics_set) return -3; len = 0; lost = 0;
  uint64_t p[] = {DRM_I915_PERF_PROP_SAMPLE_OA, 1, DRM_I915_PERF_PROP_OA_METRICS_SET, M->perf_oa_metrics_set, DRM_I915_PERF_PROP_OA_FORMAT, M->perf_oa_format, DRM_I915_PERF_PROP_OA_EXPONENT, exponent};
  struct drm_i915_perf_open_param o = {.flags = I915_PERF_FLAG_FD_CLOEXEC | I915_PERF_FLAG_FD_NONBLOCK, .num_properties = sizeof p / 16, .properties_ptr = (uintptr_t)p};
  fd = ioctl(drm, DRM_IOCTL_I915_PERF_OPEN, &o); if (fd < 0) { int e = errno; fd = -1; return -e; } return 0;
}
// fetch what has been collected; the driver keeps 16 MB, so at least every half second at the shortest interval
long oa_read(void) {
  for (;;) { if (cap - len < 1 << 20) buf = realloc(buf, cap += 32 << 20); ssize_t r = read(fd, buf + len, cap - len); if (r < 0 && errno == EINTR) continue; if (r <= 0) return r < 0 && errno != EAGAIN ? -errno : (long)len; len += r; }
}
void oa_close(void) { if (fd >= 0) close(fd); fd = -1; }
long oa_lost(void) { return lost; }
int oa_counters(char *out, int n) { int o = 0; for (int i = 0; i < M->n_counters; i++) { struct intel_perf_logical_counter *c = M->counters + i; o += snprintf(out + o, n > o ? n - o : 0, "%s|%s|%d|%d|%d\n", c->symbol_name, c->name, c->type, c->unit, !c->availability || c->availability(P)); } return o; }
void oa_info(uint64_t *o) { o[0] = P->devinfo.timestamp_frequency; o[1] = P->devinfo.n_eus; o[2] = P->devinfo.eu_threads_count; o[3] = P->devinfo.gt_max_freq; o[4] = P->devinfo.oa_timestamp_shift; o[5] = P->devinfo.oa_timestamp_mask; }
// t: end of every interval in ticks (unwrapped), d: its length, w: why the report at its end was written (1 timer, 8 another context, 16 GPU wakes up, 32 clock changed),
// v: n_counters values per interval and then the 38 raw sums over all engines that every set has; returns the number of intervals
long oa_values(uint64_t *t, uint64_t *d, uint32_t *w, double *v, long max) {
  const struct drm_i915_perf_record_header *a = 0; long n = 0; uint64_t base = 0, was = 0, mask = P->devinfo.oa_timestamp_mask; lost = 0;
  for (size_t o = 0; o + sizeof *a <= len && n < max;) {
    const struct drm_i915_perf_record_header *h = (void *)(buf + o); o += h->size; if (!h->size) break;
    if (h->type != DRM_I915_PERF_RECORD_SAMPLE) { lost++; a = 0; continue; }
    uint64_t x = intel_perf_read_record_timestamp(P, M, h) & mask; if (x + base < was) base += mask + 1; x += base; was = x;
    if (a) { struct intel_perf_accumulator acc; intel_perf_accumulate_reports(&acc, P, M, a, h); t[n] = x; d[n] = acc.deltas[M->gpu_time_offset]; w[n] = *(const uint32_t *)(h + 1) >> 19 & 0x7f;
      for (int i = 0; i < M->n_counters; i++) { struct intel_perf_logical_counter *c = M->counters + i; int f = c->storage == INTEL_PERF_LOGICAL_COUNTER_STORAGE_DOUBLE || c->storage == INTEL_PERF_LOGICAL_COUNTER_STORAGE_FLOAT; v[n * (M->n_counters + 38) + i] = f ? c->read_float(P, M, acc.deltas) : (double)c->read_uint64(P, M, acc.deltas); } for (int i = 0; i < 38; i++) v[n * (M->n_counters + 38) + M->n_counters + i] = acc.deltas[2 + i]; n++; }
    a = h;
  }
  return n;
}
