# ailab (4 Dec 2026): build knapcio's certified-head extension (inkling_cert csrc/cert_ext.cu, MIT, vendored unmodified
# from knapcio/Inkling-2-Mini-1x-DGX-Spark @ fecdf82be468) as the torch extension ailab_cert_ext, inside the production
# vLLM image, no GPU needed. cert_ext.cu #includes pico's kernels/gemv16.cu (Andy Shu, MIT); we point it at the very
# copy ailab_pico12's extensions were built from, with the same flags, so the exact pass has pico's arithmetic.
# Our own build script (not knapcio's build.py).
#   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v ~/ailab/vllm/overlay/ailab-cert:/w \
#     -v ~/ailab/vllm/overlay/ailab-pico12/src/third_party/pico:/pico:ro --entrypoint "" <image> \
#     nice -n 19 python3 /w/build_cert.py /w/src /pico /w/build /w/so
import hashlib
import os
import shutil
import sys
import time

import torch
from torch.utils import cpp_extension

SRC, PICO, BUILD, SO = (os.path.abspath(p) for p in sys.argv[1:5])
for f in (os.path.join(SRC, "cert_ext.cu"), os.path.join(SRC, "screen6.cuh"), os.path.join(SRC, "certwide_screen.cuh"),
          os.path.join(PICO, "kernels", "gemv16.cu"), os.path.join(PICO, "kernels", "dsk.h"),
          os.path.join(PICO, "kernels", "common.cuh"), os.path.join(PICO, "common", "check.h")):
    if not os.path.isfile(f):
        sys.exit(f"build_cert: {f} is missing")
os.makedirs(BUILD, exist_ok=True)
os.makedirs(SO, exist_ok=True)
cpp_extension._get_cuda_arch_flags = lambda cflags=None: []   # we pass -gencode ourselves (no GPU to query)
FLAGS = ["-gencode=arch=compute_121a,code=sm_121a", "-O3", "-std=c++20", "--expt-relaxed-constexpr", "-lineinfo",
         "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
         "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"]
INC = [PICO, SRC, "/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include"]   # cusparse.h for CUDAContext.h
name = "ailab_cert_ext"
bd = os.path.join(BUILD, name)
os.makedirs(bd, exist_ok=True)
t = time.monotonic()
ext = cpp_extension.load(name=name, sources=[os.path.join(SRC, "cert_ext.cu")], extra_cuda_cflags=FLAGS,
                         extra_cflags=["-O3", "-std=c++20"], extra_include_paths=INC, build_directory=bd, verbose=False)
so = os.path.join(bd, name + ".so")
dst = os.path.join(SO, name + ".so")
shutil.copyfile(so, dst)
sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()
attrs = sorted(a for a in dir(ext) if not a.startswith("_"))
missing = [a for a in ("screen", "exact") if a not in attrs]
print(f"{name}: built in {time.monotonic() - t:.1f} s; {dst} sha256 {sha}; attrs {attrs}")
print("torch", torch.__version__, "cuda", torch.version.cuda)
if missing:
    sys.exit(f"build_cert: the extension lacks {missing}")
