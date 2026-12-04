# ailab (4 Dec 2026): build pico's 12-bit coded BF16 GEMV (third_party/pico, Andy Shu, MIT) with the PyTorch bindings
# from knapcio's inkling_pico12 overlay (csrc/, MIT; both vendored unmodified from knapcio/Inkling-2-Mini-1x-DGX-Spark
# @ fecdf82be468) as two torch extensions, inside the production vLLM image, no GPU needed. Our own build script (not
# knapcio's build.py); flags follow pico's: sm_121a, -O3, c++20.
#   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v ~/ailab/vllm/overlay/ailab-pico12:/w --entrypoint "" <image> \
#     nice -n 19 python3 /w/build_pico12.py /w/src /w/build /w/so
import hashlib
import os
import shutil
import sys
import time

import torch
from torch.utils import cpp_extension

SRC, BUILD, SO = (os.path.abspath(p) for p in sys.argv[1:4])
PICO = os.path.join(SRC, "third_party", "pico")
os.makedirs(BUILD, exist_ok=True)
os.makedirs(SO, exist_ok=True)
cpp_extension._get_cuda_arch_flags = lambda cflags=None: []   # we pass -gencode ourselves (no GPU to query)
FLAGS = ["-gencode=arch=compute_121a,code=sm_121a", "-O3", "-std=c++20", "--expt-relaxed-constexpr", "-lineinfo",
         "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
         "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"]
INC = [PICO, "/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include"]   # cusparse.h for torch's CUDAContext.h
for name, sources in (("ailab_pico12_ext", [os.path.join(SRC, "csrc", "pico12_ext.cu"), os.path.join(PICO, "kernels", "gemv16.cu")]),
                      ("ailab_pico12_range_ext", [os.path.join(SRC, "csrc", "pico12_range.cu")])):
    bd = os.path.join(BUILD, name)
    os.makedirs(bd, exist_ok=True)
    t = time.monotonic()
    ext = cpp_extension.load(name=name, sources=sources, extra_cuda_cflags=FLAGS, extra_cflags=["-O3", "-std=c++20"],
                             extra_include_paths=INC, build_directory=bd, verbose=False)
    so = os.path.join(bd, name + ".so")
    dst = os.path.join(SO, name + ".so")
    shutil.copyfile(so, dst)
    sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    print(f"{name}: built in {time.monotonic() - t:.1f} s; {dst} sha256 {sha}; "
          f"attrs {sorted(a for a in dir(ext) if not a.startswith('_'))}")
print("torch", torch.__version__, "cuda", torch.version.cuda)
