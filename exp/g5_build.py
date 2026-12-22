"""Compile gpu.cl only and print the compiler's remarks (register spills)."""
import sys; sys.path.insert(0, "src"); import gpu
L = gpu.library(); src = open(sys.argv[1] if len(sys.argv) > 1 else "src/gpu.cl").read(); r = L.g_init(src.encode(), f"-cl-std=CL3.0 -cl-mad-enable -cl-no-signed-zeros -DMT=64 -DRR=128 {' '.join(sys.argv[2:])}".encode(), b"/tmp/claude-1000/s/808961961627/scratchpad/none/x"); print(r, L.g_msg().decode()[:3000])
