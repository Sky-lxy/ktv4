import subprocess,torch
from pathlib import Path
pkg=Path(torch.__file__).resolve().parent
subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-shared','-fPIC',f'-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}','-I'+str(pkg/'include'),'-L'+str(pkg/'lib'),'-Wl,-rpath,'+str(pkg/'lib'),'moe.cpp','-o','moe.so','-ltorch_cpu','-lc10'],check=True)

