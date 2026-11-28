# KTV4 R12_BASE · 四卡非投机解码

这是 DeepSeek V4 Flash W8A8 在节点二四张 910A 上验收并保留的推理实现。第十二轮独立重启后的正式请求（512 输入、50 输出）测得热态 TTFT **13.427 s**、TPOT **0.19168 s/token**、解码速度 **5.217 token/s**。各长度和对照配置见[原始性能报告](gptreport_12.md)。

| 目录或入口 | 内容 |
|---|---|
| [app](app) | 封存的模型、HC、attention、MoE、HCCL、worker 和 UDS 源码 |
| [native](native) 和 [build.py](build.py) | 在目标机编译 Sinkhorn、CPU GEMV、INT8 MoE 与 pinned CPU/NPU bridge |
| [settings.json](settings.json) 和 [run.sh](run.sh) | TP4、3 层主模型专家驻留、FP32 routed 归约、NUMA、44 线程和 GE 配置 |
| [resident.py](resident.py)、[matrix.py](matrix.py)、[request_once.py](request_once.py) | 启动四个 worker、预热、提交 HTTP SSE 请求并按 token 到达时间计时 |

## 构建与验证

进入本目录即可构建。运行时由外部提供已验证的 W8A8 权重、昇腾驱动、CANN 和适配的 Python 环境。节点二使用 AArch64、GCC 10.3.1、numactl、Python 3.11、torch 2.8.0+cpu、torch-npu 2.8.0 和 CANN 8.3.RC1。Python 依赖还包括 numpy 1.26.4、tokenizers 0.22.2、safetensors 0.8.0。GE 的 Python 环境使用 protobuf 3.20.3 与 setuptools 79.0.1。如环境中版本不同，可以用已配置的包安装工具把这两个版本安装到本目录的 `.deps/`。

```bash
cd releases/r12-tp4
bash run.sh build
bash run.sh smoke
```

`smoke` 使用 128 个输入 token，先预热，再通过 HTTP 生成两个 token。`bash run.sh formal` 依次执行原正式矩阵的 128→50、512→50、重复 512→50、1024→50 和 125→10。每次运行在新建的 `runs/job-*/` 下保存 `worker.log` 及 `results/*.json`。首次运行需要编译 GE 图。

可通过 `KTV4_VENV`、`KTV4_CANN_ENV`、`KTV4_MODEL_PATH` 指定虚拟环境目录、CANN 环境脚本和权重目录。节点二的默认值见 [run.sh](run.sh)。加载器检查 checkpoint 的 `.verified`，修订号为 `a037dcf99003c6a46cb12b30d83ffb5519e5fa3f`。四个 rank 使用 NPU 0–3，CPU 亲和性沿用节点二的八个 NUMA 域。其他机器应按物理拓扑核对 [bound.py](bound.py)。

完整运行所需的 KTV4 工程源码在本目录内。构建产物写入 `build/`，运行时使用同一批产物。
