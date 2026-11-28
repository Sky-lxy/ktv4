from pathlib import Path
import torch,subprocess
p=Path(torch.__file__).resolve().parent
base=(Path('../gemini-r10/moe.cpp').read_text().split('TORCH_LIBRARY(r10')[0])
Path('decode_impl.cpp').write_text(base)
subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off','-shared','-fPIC',f'-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}','-I'+str(p/'include'),'-L'+str(p/'lib'),'-Wl,-rpath,'+str(p/'lib'),'bridge.cpp','decode_impl.cpp','-o','bridge.so','-ltorch_cpu','-lc10'],check=True)

