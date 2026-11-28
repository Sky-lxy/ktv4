import subprocess
from pathlib import Path
import torch
root=Path(torch.__file__).resolve().parent
subprocess.run(['g++','-std=c++17','-O3','-march=native','-ffp-contract=off',
                '-shared','-fPIC',f'-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}',
                '-I'+str(root/'include'),'-L'+str(root/'lib'),'-Wl,-rpath,'+str(root/'lib'),
                'pair13.cpp','-o','pair13.so','-ltorch_cpu','-lc10'],check=True)

