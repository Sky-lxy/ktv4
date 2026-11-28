# KTV4 · DeepSeek V4 Flash W8A8

**当前推荐版本和完整构建入口**：[R12_BASE · 四卡 TP4](releases/r12-tp4)。

节点二的 TP4 服务源码与 2026-11-26 单请求 decode 实验。

| 目录 | 内容 |
| --- | --- |
| [ktv4-service/app](ktv4-service/app) | 服务的 API、执行器、worker 和模型实现 |
| [experiments/gemini-1126/base](experiments/gemini-1126/base) | 本轮实测基线 |
| [experiments/gemini-1126/app](experiments/gemini-1126/app) | NUMA 绑核、FP16 attention、常驻 RoPE 和 shared-first MoE 候选 |

[实验启动脚本](experiments/gemini-1126/run.sh) 使用节点二已有的 CANN、Python 环境与模型权重路径。热态 512 输入、50 输出时，基线 TTFT 为 33.214 秒、TPOT 为 1.007 秒/token，HCCL 候选为 26.293 秒、1.372 秒/token，Gloo 候选为 27.973 秒、1.622 秒/token。各组完整预热一次，正式测量一次。[实测数据](experiments/gemini-1126/summary.json)

[第 13 轮原生 MTP-1 实验](experiments/gemini-r13/README.md) 包含双 token 验证、C++ 专家计算、R12 基线源码及六组同批 HTTP 测量。
