# big experts kernels: up to 16 pairs per pass over the weights. UPS: how the 16 inputs are read, e.g. "UPN(16, 16, )"
a = "#define EACH(k1, k2, k4, k8) for (int k = 0; k < q[2]; k += 8) { int n = q[2] - k; if (n == 1) k1 else if (n == 2) k2 else if (n <= 4) k4 else k8 }"
STEP = globals().get("STEP", 16)
cl(a, a + f"\n#define STEP {STEP}" + "\n#define EACH16(k1, k2, k4, k8, k16) for (int k = 0; k < q[2]; k += STEP) { int n = q[2] - k; if (n == 1) k1 else if (n == 2) k2 else if (n <= 4) k4 else if (n <= 8) k8 else k16 }")
if UPS: cl("EACH(UPN(1, 1, ), UPN(2, 2, ), UPN(4, 4, ), UPN(8, 8, ))", f"EACH16(UPN(1, 1, ), UPN(2, 2, ), UPN(4, 4, ), UPN(8, 8, ), {UPS})")
if DNS: cl("EACH(DOWNN(1, 8, 0, 1, ), DOWNN(2, 8, 0, 2, ), DOWNN(4, 8, 0, 4, ), DOWNN(8, 8, 0, 4, ALSOD(8, 4, 8)))", f"EACH16(DOWNN(1, 8, 0, 1, ), DOWNN(2, 8, 0, 2, ), DOWNN(4, 8, 0, 4, ), DOWNN(8, 8, 0, 4, ALSOD(8, 4, 8)), {DNS})")
