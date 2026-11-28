# 第 13 轮 · 910A TP4 原生 MTP-1

这是节点二第 13 轮的实验源码。512→50 两次热测相对同批 R12 的 TPOT 分别降低 3.84% 和 4.20%，1024→50 增加 21.99%。六组 TTFT 均增加，强制拒绝后的缓存误差超过验收阈值。当前采用 R12 基线。

| 阅读顺序 | 文件 | 用途 |
|---|---|---|
| 1 | [mtp_engine13.py](mtp_engine13.py) | 贪心草稿、双 token 验证、接受与拒绝 |
| 2 | [native13.py](native13.py)、[verify13.py](verify13.py)、[pair13.cpp](pair13.cpp) | 草稿层、跨层 GE 图与双 token CPU 专家 |
| 3 | [gate13.py](gate13.py)、[layer_gate13.py](layer_gate13.py) | 压缩边界回滚、因果性与单层数值对照 |
| 4 | [worker13.py](worker13.py)、[http13.py](http13.py) | 四卡 worker、UDS 与 HTTP SSE |
| 5 | [R12_BASE/app](R12_BASE/app)、[formal_http.json](formal_http.json)、[实验报告](gptreport_13.md) | 基线源码、六组正式数据、质量与 profiler 结果 |

实机脚本沿用节点二环境。权重由 `KTV4_MODEL_PATH` 指定，Python/CANN 环境见 [environment.sh](../gemini-r4/environment.sh)。R12 的三个本机扩展由之前各轮的 [gemv.cpp](../gemini-r9/gemv.cpp)、[moe.cpp](../gemini-r10/moe.cpp)、[bridge.cpp](../gemini-r12/bridge.cpp) 编译，部署在 `R12_BASE/app`。在配好上述环境的节点上，从本目录运行 `python build13.py` 构建 `pair13.so`。已有节点二环境可用以下命令做一次四卡 smoke，运行目录名需尚未使用。

```bash
source ../gemini-r4/environment.sh
python build13.py
R13_VARIANT=mtp R10_LAYERS=0 R13_JOBNAME=review_smoke R13_MATRIX=smoke bash run_http.sh
```
