"""Download Intel's OpenCL GPU driver from its GitHub releases, check the hashes and unpack it into driver/ (nothing is installed, no root needed)."""
import hashlib, os, subprocess, sys, urllib.request
D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "driver"); N, C = "https://github.com/intel/compute-runtime/releases/download/26.27.39122.11/", "https://github.com/intel/intel-graphics-compiler/releases/download/v2.38.2/"
FILES = {
    C + "intel-igc-core-2_2.38.2+22051_amd64.deb": "3dbcbe4e716d62e9bd43a4a476d724cf772b4581dbcdd096d70df382e7ccad7e",
    C + "intel-igc-opencl-2_2.38.2+22051_amd64.deb": "e265d191590efd5491bfbbd148c144fdd40aea51e0b57f8651130d2da20b8186",
    N + "intel-opencl-icd_26.27.39122.11-0_amd64.deb": "6e447a783c99fb5634df298c135a81165be07db98672df96cdf413d22f3e6ac4",
    N + "libigdgmm12_22.10.0_amd64.deb": "6031a63d6e8a12ce61c14efc15f2c8e727061286e3820b8594e6d00615e04d54",
}
os.makedirs(D + "/deb", exist_ok=True)
for url, want in FILES.items():
    f = f"{D}/deb/{url.rsplit('/', 1)[1]}"
    if not os.path.exists(f): print("downloading", os.path.basename(f)); urllib.request.urlretrieve(url, f)
    if hashlib.sha256(open(f, "rb").read()).hexdigest() != want: os.remove(f); sys.exit(f"{f}: wrong hash, removed")
    subprocess.run(["dpkg-deb", "-x", f, D + "/root"], check=True)
print("driver unpacked in", D)
