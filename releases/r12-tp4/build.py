"""Build all four native libraries for the active aarch64 PyTorch installation."""
from pathlib import Path
import os
import subprocess
import tempfile

import torch

root = Path(__file__).resolve().parent
src = root / "native"
pkg = Path(torch.__file__).resolve().parent
dest = root / "build"
dest.mkdir(exist_ok=True)

with tempfile.TemporaryDirectory(dir=dest) as tmp:
    out = Path(tmp)
    compiler = os.environ.get("CXX", "g++")
    def build(name, inputs, flags, libs=()):
        subprocess.run([compiler, "-O3", "-shared", "-fPIC", *flags, *map(str,inputs),
                        "-o", str(out/name), *libs], check=True)
    build("sink.so", [src/"sink.cpp"], ["-ffp-contract=off"])
    build("libmoe.so", [src/"gemv.cpp"], ["-std=c++17", "-march=native", "-fopenmp"])
    flags = ["-std=c++17", "-march=native", "-ffp-contract=off",
             f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
             "-I"+str(pkg/"include"), "-L"+str(pkg/"lib"), "-Wl,-rpath,"+str(pkg/"lib")]
    libs = ["-ltorch_cpu", "-lc10"]
    build("moe.so", [src/"moe.cpp"], flags, libs)
    impl, marker, _ = (src/"moe.cpp").read_text().partition("TORCH_LIBRARY(r10")
    if not marker:
        raise ValueError("missing r10 registration in moe.cpp")
    (out/"decode_impl.cpp").write_text(impl)
    build("bridge.so", [src/"bridge.cpp", out/"decode_impl.cpp"], flags, libs)
    for name in ["sink.so", "libmoe.so", "moe.so", "bridge.so"]:
        (out/name).replace(dest/name)
