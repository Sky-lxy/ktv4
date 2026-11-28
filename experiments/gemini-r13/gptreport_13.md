# 第十三轮 · KTV4 原生 MTP-1，节点二 TP4

同批热态请求已完成 6/6 组。R13 有 3 组 TPOT 降低，6 组 TTFT 增加，5 组的全部输出 token 与 R12 一致。质量集已完成 20/20 题，其中 9 题的 64 个输出 token 全部与 R12 相同。原生双 token 路径通过强制回滚门限的 rank 数为 0/4。单层真实 hidden 与因果性检查通过 12/12。严格数值验收未通过，继续使用 R12_BASE。

512→50 每个验证步耗时 355.1 ms，实际发出 1.96 token。1024→50 每步耗时 352.5 ms，草稿接受率降至 56.25%，每步只发出 1.53 token。接受率下降使一次双 token 验证的成本分摊到更少的输出上。

强制拒绝后的缓存与单步参考超过容差。固定前缀的重复验证也有差异，因此现有数据无法将输出分叉归因于单一数值误差或排除回滚影响。

运行日期 2026-11-28。四卡使用 NPU 0–3、44 个 OpenMP 线程、分 rank NUMA membind、PASSIVE / INFINITE、关闭 prefill padding。R12 基线清单已逐文件校验，候选使用独立目录。

## 主模型与草稿层内存

草稿层使用检查点的 31 个 NPU 参数，各 rank 分别持有 64 个 CPU INT8 专家。已检查独立 embedding / head 的设备地址、head 的 FP32 dtype 以及所有专家字段。下表是静态整卡占用，单位 MiB。

| 主模型驻留专家层数 | 草稿层 | NPU 0 | NPU 1 | NPU 2 | NPU 3 |
|---:|---|---:|---:|---:|---:|
| 0 | 关 | 9177 | 9178 | 9179 | 9175 |
| 0 | 开 | 10005 | 10006 | 10007 | 10003 |
| 1 | 开 | 13081 | 13082 | 13083 | 13079 |
| 2 | 开 | 16157 | 16158 | 16159 | 16155 |
| 3 | 开 | 19233 | 19234 | 19235 | 19230 |

rank 0 的 torch 分配量从 6697.28 增至 7634.25 MiB，增加 936.97 MiB。整卡占用与分配器统计口径不同。

## 双 token 专家计算

第 4 层 rank 0 的实权重，两个独立激活，各命中两个本地专家。输入使用构造路由。每种路径预热后执行 200 次，段首和段尾同步。输出误差比较两条路径的最终 FP16。

| 两个 token 的共同专家数 | 两次单 token，ms | 合并一次，ms | 耗时变化 | 最大绝对差 |
|---:|---:|---:|---:|---:|
| 0 | 3.395 | 3.663 | +7.9% | 0 |
| 1 | 2.583 | 2.874 | +11.3% | 0 |
| 2 | 2.028 | 2.255 | +11.2% | 0 |

## 回滚与图精度

第一次整模型 125→20 对照，主模型用 R12 单 token 前向串行验证两枚输入。独立运行参考后重新 prefill，在 pos=126 首次完整状态检查时停下，前三个输出 ID 为 1148、6656、4497，与参考相同。四 rank 的最大状态误差为 3.28125–3.296875。

另一组从同一份 post-prefill 状态分支，在 pos=126、130、134 主动执行并撤销第二枚 token，覆盖 ratio=4 与 128 压缩边界。直接比较同一已提交状态在试写前和撤销后的 43 层 KV/Compressor 及草稿环形缓存。
- fork_rank0 三个边界的最大误差 [0, 0, 0]，20 token 与本次单步对照一致为 True。
- fork_rank1 三个边界的最大误差 [0, 0, 0]，20 token 与本次单步对照一致为 True。
- fork_rank2 三个边界的最大误差 [0, 0, 0]，20 token 与本次单步对照一致为 True。
- fork_rank3 三个边界的最大误差 [0, 0, 0]，20 token 与本次单步对照一致为 True。

单层 GE 检查使用第 5 层实权重和已捕获输入，第二行由第一行移位构造，两行复用同一组 RoPE 表。以下比较双行图的中间输出、写入状态与两次独立单行 eager。

| 位置 | 压缩触发 | 中间输出最大误差 | 完整写后状态最大误差 | 撤销后与独立单步的最大误差 |
|---:|---|---:|---:|---:|
| 533 | 均无 | 0.00390625 | 0.001953125 | 0.001953125 |
| 638 | 第二行 | 0.00390625 | 0.001953125 | 0.001953125 |
| 639 | 第一行 | 0.00390625 | 0.001953125 | 0.001953125 |

中间输出指标含 packed 输入、专家 ID、权重和残差分量，尚未证明完整层输出达标。隔离复测中 pos=638 的四个被保护槽在四 rank 上与旧值完全一致。同一 eager 对照重复也出现差异，不能把跨运行差异全部归因于回滚或 GE。

## HTTP 测量

R12 历史 512→50 TTFT 13.427 s、TPOT 0.191684 s/token，属于上一轮。下表只收录本轮 HTTP 客户端收到完整输出的记录。TPOT 按首末 token 的到达间隔除以输出数减一。

| 运行 | 请求 | TTFT，s | 有效 TPOT，s/token | tok/s | 接受步 / 验证步 | 草稿 prefill，ms |
|---|---|---:|---:|---:|---:|---:|
| baseline_formal | hot_1024 | 25.042 | 0.189206 | 5.285 | 0/0 | 0.00 |
| baseline_formal | hot_125 | 4.967 | 0.187010 | 5.347 | 0/0 | 0.00 |
| baseline_formal | hot_128 | 5.081 | 0.188247 | 5.312 | 0/0 | 0.00 |
| baseline_formal | hot_512 | 13.425 | 0.188817 | 5.296 | 0/0 | 0.00 |
| baseline_formal | hot_512x100 | 13.456 | 0.218025 | 4.587 | 0/0 | 0.00 |
| baseline_formal | hot_repeat512 | 13.505 | 0.189694 | 5.272 | 0/0 | 0.00 |
| baseline_formal | q01 | 293.749 | 0.220339 | 4.538 | 0/0 | 0.00 |
| baseline_formal | q02 | 290.597 | 0.190758 | 5.242 | 0/0 | 0.00 |
| baseline_formal | q03 | 257.926 | 0.187997 | 5.319 | 0/0 | 0.00 |
| baseline_formal | q04 | 262.794 | 0.189606 | 5.274 | 0/0 | 0.00 |
| baseline_formal | q05 | 1.738 | 0.186378 | 5.365 | 0/0 | 0.00 |
| baseline_formal | q06 | 254.552 | 0.188097 | 5.316 | 0/0 | 0.00 |
| baseline_formal | q07 | 1.847 | 0.189112 | 5.288 | 0/0 | 0.00 |
| baseline_formal | q08 | 291.469 | 0.186973 | 5.348 | 0/0 | 0.00 |
| baseline_formal | q09 | 1.650 | 0.191193 | 5.230 | 0/0 | 0.00 |
| baseline_formal | q10 | 1.853 | 0.188629 | 5.301 | 0/0 | 0.00 |
| baseline_formal | q11 | 254.933 | 0.189621 | 5.274 | 0/0 | 0.00 |
| baseline_formal | q12 | 255.980 | 0.189985 | 5.264 | 0/0 | 0.00 |
| baseline_formal | q13 | 2.180 | 0.187166 | 5.343 | 0/0 | 0.00 |
| baseline_formal | q14 | 2.324 | 0.188437 | 5.307 | 0/0 | 0.00 |
| baseline_formal | q15 | 1.955 | 0.190605 | 5.246 | 0/0 | 0.00 |
| baseline_formal | q16 | 388.478 | 0.220368 | 4.538 | 0/0 | 0.00 |
| baseline_formal | q17 | 396.924 | 0.202888 | 4.929 | 0/0 | 0.00 |
| baseline_formal | q18 | 387.606 | 0.187922 | 5.321 | 0/0 | 0.00 |
| baseline_formal | q19 | 351.827 | 0.189282 | 5.283 | 0/0 | 0.00 |
| baseline_formal | q20 | 397.303 | 0.215898 | 4.632 | 0/0 | 0.00 |
| baseline_formal | warm_1024 | 528.862 | 1.593271 | 0.628 | 0/0 | 0.00 |
| baseline_formal | warm_125 | 59.836 | 2.699413 | 0.370 | 0/0 | 0.00 |
| baseline_formal | warm_128 | 407.044 | 2.488891 | 0.402 | 0/0 | 0.00 |
| baseline_formal | warm_512 | 419.127 | 1.597472 | 0.626 | 0/0 | 0.00 |
| baseline_formal | warm_512x100 | 13.475 | 0.205079 | 4.876 | 0/0 | 0.00 |
| baseline_formal | warm_repeat512 | 13.439 | 0.186517 | 5.361 | 0/0 | 0.00 |
| mtp_formal | eager_1024 | 26.840 | 1.594900 | 0.627 | 19/30 | 0.00 |
| mtp_formal | eager_128 | 6.385 | 1.746066 | 0.573 | 20/29 | 0.00 |
| mtp_formal | eager_512 | 15.207 | 1.033590 | 0.968 | 50/50 | 0.00 |
| mtp_formal | hot_1024 | 25.737 | 0.230819 | 4.332 | 18/32 | 564.47 |
| mtp_formal | hot_125 | 5.258 | 0.234576 | 4.263 | 3/6 | 132.34 |
| mtp_formal | hot_128 | 5.194 | 0.197965 | 5.051 | 21/28 | 129.33 |
| mtp_formal | hot_512 | 13.882 | 0.181563 | 5.508 | 25/25 | 343.06 |
| mtp_formal | hot_512x100 | 13.934 | 0.198622 | 5.035 | 50/50 | 343.83 |
| mtp_formal | hot_repeat512 | 13.940 | 0.181731 | 5.503 | 25/25 | 341.61 |
| mtp_formal | prof_accept3_0 | 13.835 | 0.234152 | 4.271 | 3/3 | 321.41 |
| mtp_formal | prof_reject_0 | 86.579 | 24.289958 | 0.041 | 1/2 | 52.42 |
| mtp_formal | q01 | 83.782 | 0.217919 | 4.589 | 29/35 | 25736.76 |
| mtp_formal | q02 | 73.443 | 0.203707 | 4.909 | 28/36 | 16165.41 |
| mtp_formal | q03 | 66.033 | 0.202314 | 4.943 | 28/36 | 13757.13 |
| mtp_formal | q04 | 67.823 | 0.195742 | 5.109 | 28/35 | 14023.10 |
| mtp_formal | q05 | 2.072 | 0.184298 | 5.426 | 30/33 | 68.98 |
| mtp_formal | q06 | 60.245 | 0.190380 | 5.253 | 29/34 | 9567.57 |
| mtp_formal | q07 | 2.003 | 0.179779 | 5.562 | 31/32 | 55.35 |
| mtp_formal | q08 | 67.066 | 0.189377 | 5.280 | 30/34 | 8384.41 |
| mtp_formal | q09 | 1.913 | 0.190253 | 5.256 | 30/34 | 59.50 |
| mtp_formal | q10 | 2.327 | 0.201749 | 4.957 | 28/36 | 54.01 |
| mtp_formal | q11 | 61.915 | 0.195033 | 5.127 | 29/35 | 10103.89 |
| mtp_formal | q12 | 59.764 | 0.182301 | 5.485 | 31/33 | 9394.67 |
| mtp_formal | q13 | 2.032 | 0.187810 | 5.325 | 29/34 | 64.77 |
| mtp_formal | q14 | 2.089 | 0.190241 | 5.256 | 30/34 | 56.35 |
| mtp_formal | q15 | 1.808 | 0.201071 | 4.973 | 27/36 | 48.19 |
| mtp_formal | q16 | 111.126 | 1.203114 | 0.831 | 30/33 | 32584.20 |
| mtp_formal | q17 | 92.539 | 0.201352 | 4.966 | 29/34 | 14031.32 |
| mtp_formal | q18 | 93.617 | 0.183477 | 5.450 | 30/33 | 14048.66 |
| mtp_formal | q19 | 86.762 | 0.177483 | 5.634 | 31/32 | 13673.03 |
| mtp_formal | q20 | 133.759 | 0.201737 | 4.957 | 30/33 | 51601.18 |
| mtp_formal | warm_1024 | 93.715 | 4.500731 | 0.222 | 23/26 | 2145.14 |
| mtp_formal | warm_125 | 62.595 | 2.473228 | 0.404 | 3/6 | 2085.42 |
| mtp_formal | warm_128 | 97.957 | 5.216166 | 0.192 | 21/28 | 27298.02 |
| mtp_formal | warm_512 | 77.339 | 3.640257 | 0.275 | 25/25 | 1901.71 |
| mtp_formal | warm_512x100 | 13.829 | 0.191081 | 5.233 | 50/50 | 320.13 |
| mtp_formal | warm_repeat512 | 14.010 | 0.179442 | 5.573 | 25/25 | 317.55 |
| screen_0 | hot_1024 | 25.922 | 0.257656 | 3.881 | 13/36 | 565.05 |
| screen_0 | hot_512 | 13.796 | 0.177005 | 5.650 | 25/25 | 321.92 |
| screen_0 | warm_1024 | 92.118 | 4.927400 | 0.203 | 20/29 | 2101.92 |
| screen_0 | warm_512 | 87.589 | 5.451725 | 0.183 | 25/25 | 1817.81 |
| screen_1 | hot_1024 | 25.775 | 0.244526 | 4.090 | 16/34 | 570.72 |
| screen_1 | hot_512 | 14.090 | 0.179952 | 5.557 | 25/25 | 315.96 |
| screen_1 | warm_1024 | 136.598 | 4.901299 | 0.204 | 21/28 | 46292.56 |
| screen_1 | warm_512 | 136.649 | 5.753320 | 0.174 | 25/25 | 47010.58 |
| screen_2 | hot_1024 | 25.519 | 0.236279 | 4.232 | 15/34 | 566.36 |
| screen_2 | hot_512 | 13.762 | 0.178107 | 5.615 | 25/25 | 320.23 |
| screen_2 | warm_1024 | 93.572 | 4.883071 | 0.205 | 24/26 | 2072.80 |
| screen_2 | warm_512 | 95.057 | 5.759379 | 0.174 | 25/25 | 1864.01 |
| screen_3 | hot_1024 | 25.936 | 0.185308 | 5.396 | 23/26 | 570.31 |
| screen_3 | hot_512 | 13.960 | 0.179918 | 5.558 | 25/25 | 320.41 |
| screen_3 | warm_1024 | 92.758 | 5.101341 | 0.196 | 18/31 | 2035.06 |
| screen_3 | warm_512 | 98.519 | 5.796005 | 0.173 | 25/25 | 1791.28 |
| smoke_mtp1 | hot_smoke | 5.092 | 0.240209 | 4.163 | 1/2 | 126.93 |
| smoke_mtp1 | warm_smoke | 90.192 | 119.881425 | 0.008 | 1/2 | 2005.02 |

## 验收范围

- baseline_formal 已采样四卡最大 HBM 为 [25420, 25420, 25422, 25418] MiB。
- mtp_formal 已采样四卡最大 HBM 为 [17139, 17141, 17139, 17138] MiB。
- screen_0 已采样四卡最大 HBM 为 [16835, 16838, 16835, 16834] MiB。
- screen_1 已采样四卡最大 HBM 为 [19913, 19913, 19914, 19910] MiB。
- screen_2 已采样四卡最大 HBM 为 [22988, 22988, 22988, 22986] MiB。
- screen_3 已采样四卡最大 HBM 为 [26063, 26065, 26063, 26062] MiB。
- smoke_mtp1 已采样四卡最大 HBM 为 [13999, 14000, 14000, 13996] MiB。

正式六组同批净加速、四档驻留层 1024 峰值筛选、20 题质量及连续 3 接受与 1 拒绝的 profiler 以对应完整记录为准。未完成的场景不计入验收。短请求只有一次热测，无法外推 512→50 或 1024→50 的稳态速度。

远端原始数据位于节点二 ~/ds-v4-flash/experiments/gemini-r13/。浮点误差、逐 rank 回滚、显存、HTTP 到达时间与本轮进程清单均可从证据包复核。

## 正式同批对照

采集状态为 `matrix_complete`。

| 请求 | R12 TTFT / TPOT，s | R13 TTFT / TPOT，s | 有效 tok/s | 解码加速比 | 验证步，ms | 接受率 | token/步 | 草稿 prefill，ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hot_128 | 5.081 / 0.188247 | 5.194 / 0.197965 | 5.051 | 0.951× | 345.60 | 75.0% | 1.750 | 129.33 |
| hot_512 | 13.425 / 0.188817 | 13.882 / 0.181563 | 5.508 | 1.040× | 355.07 | 100.0% | 1.960 | 343.06 |
| hot_repeat512 | 13.505 / 0.189694 | 13.940 / 0.181731 | 5.503 | 1.044× | 355.33 | 100.0% | 1.960 | 341.61 |
| hot_512x100 | 13.456 / 0.218025 | 13.934 / 0.198622 | 5.035 | 1.098× | 392.45 | 100.0% | 1.980 | 343.83 |
| hot_1024 | 25.042 / 0.189206 | 25.737 / 0.230819 | 4.332 | 0.820× | 352.53 | 56.2% | 1.531 | 564.47 |
| hot_125 | 4.967 / 0.187010 | 5.258 / 0.234576 | 4.263 | 0.797× | 350.81 | 50.0% | 1.500 | 132.34 |

主模型不同驻留层数使用独立进程测量。

| 驻留层数 | 512→50 TPOT，s/token | 1024→50 完整结束 | 全流程最高采样 HBM，MiB |
|---:|---:|---|---:|
| 1 | 0.1799522420410447 | True | 19914 |
| 2 | 0.178107042244531 | True | 22988 |
| 3 | 0.17991817346892833 | True | 26065 |
| 0 | 0.17700525122452337 | True | 16838 |

正式候选使用 0 层主模型专家驻留。

### 每组请求的收益与代价

每组各取一次独立预热后的 HTTP 请求。下表按实际发送的 token 计算，最后一步受输出长度限制时只计已发送的 token。草稿 prefill 是首 token 路径中的一个子区间，TTFT 差还包括同次运行的其他变化。

| 输入→输出 | TTFT 变化，s | TPOT 变化 | 两组完整输出 ID 相同 | 主模型双 token 验证，ms/步 | 接受时草稿 T=2，ms/步 | 拒绝时草稿 T=1，ms/步 |
|---|---:|---:|---|---:|---:|---:|
| 128→50 | +0.113 | +5.16% | 是 | 331.45 | 13.60 | 11.70 |
| 512→50 | +0.456 | -3.84% | 是 | 339.30 | 15.31 | — |
| 512→50（重复） | +0.434 | -4.20% | 是 | 340.75 | 14.11 | — |
| 512→100 | +0.478 | -8.90% | 是 | 376.56 | 15.40 | — |
| 1024→50 | +0.695 | +21.99% | 否 | 336.69 | 14.39 | 12.89 |
| 125→10 | +0.290 | +25.44% | 是 | 335.71 | 15.07 | 11.77 |

同一 125-token 输入，R12 的 10-token 请求取前四枚，R13 早期短测请求生成四枚。四枚 ID 一致为 True。首枚到第四枚的平均间隔分别为 0.183628 与 0.240209 秒/token。请求的输出上限不同，此处只比较前三个间隔。

## 20 题自由生成

| 类别 | 题数 | 逐请求平均接受率 | token/验证步 | 有效 tok/s | 全序列相同题数 | 逐位置 ID 一致率 | 答案正确 |
|---|---:|---:|---:|---:|---:|---:|---:|
| zh | 5 | 81.9% | 1.800 | 4.980 | 2 | 88.1% | — |
| en | 5 | 87.3% | 1.853 | 5.255 | 3 | 82.8% | — |
| math_code | 5 | 85.1% | 1.831 | 5.228 | 2 | 65.9% | 5 |
| long | 5 | 91.0% | 1.909 | 2.542 | 2 | 65.6% | 5 |

math_code 的同批 R12 答案正确 5/5，R13 正确 5/5。

long 的同批 R12 答案正确 5/5，R13 正确 5/5。

**q01** 首次分叉在第 61 个输出 token。

北京、上海、广州三座城市中，哪座是中国首都？先给答案，再解释。

R12 原文

```text
北京是中国首都。  

**解释**：  
北京是中华人民共和国的政治中心、文化中心、国际交往中心和科技创新中心，自1949年新中国成立以来一直作为首都。上海和广州分别是经济中心和南方重要城市，但并非首都。根据中国宪法规定，北京是国家的最高行政机关、立法机关和
```

R13 原文

```text
北京是中国首都。  

**解释**：  
北京是中华人民共和国的政治中心、文化中心、国际交往中心和科技创新中心，自1949年新中国成立以来一直作为首都。上海和广州分别是经济中心和南方重要城市，但并非首都。根据中国宪法规定，北京是国家的最高行政机关所在地。因此，
```

**q02** 首次分叉在第 32 个输出 token。

三个盒子从左到右为红、蓝、绿。蓝盒左边是什么颜色？

R12 原文

```text
根据描述，三个盒子从左到右的顺序是：红、蓝、绿。  
蓝盒左边是红盒，所以蓝盒左边的颜色是 **红色**。  

答案：红色。  

（注意：题目中“蓝盒左边”指的是紧邻左边的盒子，即第一个盒子。）  

最终答案
```

R13 原文

```text
根据描述，三个盒子从左到右的顺序是：红、蓝、绿。  
蓝盒左边是红盒，所以蓝盒左边的颜色是**红色**。  

答案：红色。  

（注意：题目中“蓝盒左边”指的是紧邻左边的盒子，即第一个盒子。）  

最终答案
```

**q03** 首次分叉在第 27 个输出 token。

一杯冰水里仍有冰浮在水面。冰融化后水位如何变化？说明前提。

R12 原文

```text
这是一个经典的物理问题。答案是：**水位不变**。

### 前提条件
1. **冰是纯净水结成的冰**（不含气泡、杂质或盐分）。
2. **冰漂浮在纯净水上**（不是盐水或其它液体）。
3. **容器是柱形或直壁的
```

R13 原文

```text
这是一个经典的物理问题。答案是：**水位不变**。

### 前提条件
1. **冰是纯净水结成的**（不含气泡、杂质或盐分）。
2. **杯中的水也是纯净水**（不是盐水或其他溶液）。
3. **系统处于热平衡状态**（冰水
```

**q09** 首次分叉在第 42 个输出 token。

Translate “The library is closed on Mondays” into Spanish.

R12 原文

```text
Here is the translation:

**“La biblioteca está cerrada los lunes.”** 

Alternatively, if you want to emphasize that it is closed *every* Monday (as a rule), you could also say:
**“La biblioteca cierra los lunes.”** (The library closes on Mondays.)
```

R13 原文

```text
Here is the translation:

**“La biblioteca está cerrada los lunes.”** 

Alternatively, if you want to emphasize that it is closed *every* Monday (as a rule), you could say:
**“La biblioteca cierra los lunes.”** (The library closes on Mondays.) 


```

**q10** 首次分叉在第 28 个输出 token。

All robins are birds. Does it follow that every bird is a robin? Explain.

R12 原文

```text
This is a classic example of a logical fallacy known as **affirming the consequent** or simply **converse error**.

Here is the breakdown:

1.  **The given statement:** "All robins are birds." This means the set of "robins" is a subset of the set of "birds."
2
```

R13 原文

```text
This is a classic example of a logical fallacy known as **affirming the consequent** or simply **converse error**.

Here is the reasoning:

1.  **Statement:** All robins are birds. (If something is a robin, then it is a bird.)
2.  **Question:** Does it follow
```

**q11** 首次分叉在第 17 个输出 token。

What is 37 times 24? Give the number first and show a check.

R12 原文

```text
37 times 24 is 888.

**Check:**  
We can verify by using the distributive property:  
37 × 24 = 37 × (20 + 4) = (37 × 20) + (37 × 4)  
37 × 20 = 740  
37 × 4 =
```

R13 原文

```text
37 times 24 is 888.

**Check:**  
We can verify by breaking it apart:  
37 × 24 = 37 × (20 + 4) = (37 × 20) + (37 × 4) = 740 + 148 = 888. ✅

Or, using
```

**q14** 首次分叉在第 38 个输出 token。

In Python, what is sorted(set([3,1,3,2]))? Show the resulting list.

R12 原文

```text
The expression `sorted(set([3,1,3,2]))` will produce the list `[1, 2, 3]`.

Here's what happens step by step:

1. `set([3,1,3,2])` creates a set from the list, which removes duplicates: `
```

R13 原文

```text
The expression `sorted(set([3,1,3,2]))` will produce the list `[1, 2, 3]`.

Here's what happens step by step:
1. `set([3,1,3,2])` creates a set, which removes duplicates, giving `{1
```

**q15** 首次分叉在第 10 个输出 token。

Return a one-line Python function square(x) that returns x squared.

R12 原文

```text
```python
square = lambda x: x * x
```  # or: def square(x): return x * x  (but lambda is one line)  # or: square = lambda x: x**2  # or: square = lambda x: pow(x, 2)  # or:
```

R13 原文

```text
```python
square = lambda x: x ** 2
```  # or: def square(x): return x * x  (but lambda is one line)  # Note: The comment is not part of the function.  # The function itself is: square = lambda x: x ** 2 
```

**q16** 首次分叉在第 11 个输出 token。

Read this independent field log.
Station 01 recorded 28 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 02 recorded 45 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 03 recorded 62 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 04 recorded 79 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 05 recorded 96 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 06 recorded 113 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 07 recorded 17 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 08 recorded 34 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 09 recorded 51 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 10 recorded 68 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 11 recorded 85 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 12 recorded 102 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 13 recorded 119 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 14 recorded 23 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 15 recorded 40 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 16 recorded 57 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 17 recorded 74 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Station 18 recorded 91 parts per thousand during the morning water sampling survey. A second observer checked the salinity entry against the signed field sheet before release.
Which station reported the highest reading? Give station number and value first, then summarize the validation procedure.

R12 原文

```text
Based on the field log, the highest reading was reported at **Station 13** with a value of **119 parts per thousand**.

**Validation Procedure Summary:**  
For each station, after the salinity reading was recorded during the morning water sampling survey, a second observer independently checked the entry against the signed field sheet before the
```

R13 原文

```text
Based on the field log, the highest reading was recorded at **Station 13** with a value of **119 parts per thousand**.

**Validation Procedure Summary:**
For each station, after the initial salinity reading was recorded during the morning water sampling survey, a second observer independently checked the salinity entry against the original signed field
```

**q18** 首次分叉在第 26 个输出 token。

Read this independent field log.
Station 01 recorded 74 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 02 recorded 91 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 03 recorded 108 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 04 recorded 12 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 05 recorded 29 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 06 recorded 46 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 07 recorded 63 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 08 recorded 80 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 09 recorded 97 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 10 recorded 114 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 11 recorded 18 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 12 recorded 35 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 13 recorded 52 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 14 recorded 69 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 15 recorded 86 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 16 recorded 103 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 17 recorded 120 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 18 recorded 24 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 19 recorded 41 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Station 20 recorded 58 crates during the morning orchard survey. A second observer checked the harvest entry against the signed field sheet before release.
Which station reported the highest reading? Give station number and value first, then summarize the validation procedure.

R12 原文

```text
Based on the field log, the station with the highest reading is:

**Station 17** with **120 crates**.

**Validation Procedure Summary:**
For each station, after the initial crate count was recorded during the morning orchard survey, a second observer independently checked the harvest entry against the signed field sheet before the data
```

R13 原文

```text
Based on the field log, the station with the highest reading is:

**Station 17** with **120 crates**.

### Summary of the Validation Procedure
For each station, after the initial crate count was recorded during the morning orchard survey, a **second observer** independently checked the harvest entry against the **signed
```

**q20** 首次分叉在第 11 个输出 token。

Read this independent field log.
Station 01 recorded 120 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 02 recorded 24 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 03 recorded 41 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 04 recorded 58 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 05 recorded 75 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 06 recorded 92 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 07 recorded 109 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 08 recorded 13 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 09 recorded 30 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 10 recorded 47 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 11 recorded 64 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 12 recorded 81 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 13 recorded 98 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 14 recorded 115 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 15 recorded 19 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 16 recorded 36 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 17 recorded 53 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 18 recorded 70 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 19 recorded 87 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 20 recorded 104 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 21 recorded 121 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Station 22 recorded 25 wagons during the morning rail freight survey. A second observer checked the dispatch entry against the signed field sheet before release.
Which station reported the highest reading? Give station number and value first, then summarize the validation procedure.

R12 原文

```text
Based on the field log, the highest reading was recorded at **Station 21** with **121 wagons**.

**Validation Procedure Summary:**
For each station, after the initial count of wagons was recorded, a second observer independently verified the dispatch entry against the signed field sheet before the data was released. This double-checking
```

R13 原文

```text
Based on the field log, the highest reading was reported by **Station 21** with **121 wagons**.

**Summary of the validation procedure:**  
For each station, after the initial wagon count was recorded during the morning rail freight survey, a second observer independently verified the dispatch entry by comparing it against the signed field sheet
```

## 原生双 token 压缩边界

- ge_hard_rank0 20 token 一致为 True。位置与误差为 [(126, 0.11962890625), (130, 0.11962890625), (134, 0.11962890625)]。
- ge_hard_rank1 20 token 一致为 True。位置与误差为 [(126, 0.1181640625), (130, 0.1181640625), (134, 0.1181640625)]。
- ge_hard_rank2 20 token 一致为 True。位置与误差为 [(126, 0.1181640625), (130, 0.1181640625), (134, 0.1181640625)]。
- ge_hard_rank3 20 token 一致为 True。位置与误差为 [(126, 0.11865234375), (130, 0.11865234375), (134, 0.11865234375)]。
- ge_reject_isolation_rank0 固定同一已提交前缀，重复同一草稿与替换被拒草稿的最大状态误差分别为 pos=126 (0.03125, 0.046875)、pos=130 (0.0117188, 0.0117188)、pos=134 (0.015625, 0.0214844)。
- ge_reject_isolation_rank1 固定同一已提交前缀，重复同一草稿与替换被拒草稿的最大状态误差分别为 pos=126 (0.03125, 0.046875)、pos=130 (0.015625, 0.00976562)、pos=134 (0.0117188, 0.0195312)。
- ge_reject_isolation_rank2 固定同一已提交前缀，重复同一草稿与替换被拒草稿的最大状态误差分别为 pos=126 (0.03125, 0.046875)、pos=130 (0.0136719, 0.0117188)、pos=134 (0.0078125, 0.0205078)。
- ge_reject_isolation_rank3 固定同一已提交前缀，重复同一草稿与替换被拒草稿的最大状态误差分别为 pos=126 (0.03125, 0.046875)、pos=130 (0.0117188, 0.0117188)、pos=134 (0.0078125, 0.0227356)。
- layer_hidden_rank0，层 5，位置 125，两行完整 hidden 的最大绝对误差 [0.000244140625, 0.000732421875]，eager 重复误差 0.0003662109375，验收 True。
- layer_hidden_rank0，层 5，位置 126，两行完整 hidden 的最大绝对误差 [0.00048828125, 0.000244140625]，eager 重复误差 0.000244140625，验收 True。
- layer_hidden_rank0，层 5，位置 127，两行完整 hidden 的最大绝对误差 [0.000244140625, 0.000244140625]，eager 重复误差 0.000244140625，验收 True。
- layer_hidden_rank1，层 5，位置 125，两行完整 hidden 的最大绝对误差 [0.000244140625, 0.00048828125]，eager 重复误差 0.00048828125，验收 True。
- layer_hidden_rank1，层 5，位置 126，两行完整 hidden 的最大绝对误差 [0.00048828125, 0.000244140625]，eager 重复误差 0.00048828125，验收 True。
- layer_hidden_rank1，层 5，位置 127，两行完整 hidden 的最大绝对误差 [0.000244140625, 0.000244140625]，eager 重复误差 0.000244140625，验收 True。
- layer_hidden_rank2，层 5，位置 125，两行完整 hidden 的最大绝对误差 [0.000244140625, 0.00048828125]，eager 重复误差 0.00048828125，验收 True。
- layer_hidden_rank2，层 5，位置 126，两行完整 hidden 的最大绝对误差 [0.00048828125, 0.000244140625]，eager 重复误差 0.00048828125，验收 True。
- layer_hidden_rank2，层 5，位置 127，两行完整 hidden 的最大绝对误差 [0.000244140625, 0.000244140625]，eager 重复误差 0.000244140625，验收 True。
- layer_hidden_rank3，层 5，位置 125，两行完整 hidden 的最大绝对误差 [0.000244140625, 0.000732421875]，eager 重复误差 0.0003662109375，验收 True。
- layer_hidden_rank3，层 5，位置 126，两行完整 hidden 的最大绝对误差 [0.00048828125, 0.000244140625]，eager 重复误差 0.000244140625，验收 True。
- layer_hidden_rank3，层 5，位置 127，两行完整 hidden 的最大绝对误差 [0.000244140625, 0.000244140625]，eager 重复误差 0.000244140625，验收 True。

串行验证器接受率及自由生成一致性

- 128→50 接受率 68.97%，逐位置一致率 88.00%。
- 512→100 接受率 100.00%，逐位置一致率 100.00%。
- 1024→50 接受率 63.33%，逐位置一致率 58.00%。

## Rank 0 Profiler

各主机区间报告墙钟时间，设备任务按各自时长累计。重叠任务的累计值不能直接与墙钟相加。

R12 上轮 rank 0 单 token 参考（位置 / 墙钟）为 533 / 200.44 ms、534 / 200.55 ms、535 / 193.34 ms。

| 实采步骤 | 总墙钟，ms | 主模型，ms | 草稿，ms | 回滚，ms | UDS 发送，ms | 其他主机时间，ms |
|---|---:|---:|---:|---:|---:|---:|
| accept3_0 R13_verify_step_0 | 421.53 | 404.25 | 16.58 | — | 0.14 | 0.56 |
| accept3_0 R13_verify_step_1 | 414.36 | 396.46 | 17.09 | — | 0.14 | 0.66 |
| accept3_0 R13_verify_step_2 | 417.03 | 398.48 | 17.90 | — | 0.14 | 0.50 |
| reject_0 R13_verify_step_0 | 469.13 | 432.64 | 18.15 | 17.21 | 0.18 | 0.95 |

采样位于主模型与草稿区间内部。以下明细中的设备任务按时间窗归属，子区间与父区间重复覆盖。

- accept3_0 R13_verify_step_0 共 421.533 ms。分项为 {"sampling_1": {"host_wall_ms": 3.98625, "device_task_sums_ms": {"other_device": 0.8899399999999998, "HCCL": 0.70662}, "host_inclusive_ms": {"host_aten_copy_inclusive": 2.00011, "host_sync_inclusive": 0.4088}, "kernel_count": 5}, "R13_target_43_layers": {"host_wall_ms": 404.25275, "device_task_sums_ms": {"other_device": 101.02142000000165, "HCCL": 32.8667}, "host_inclusive_ms": {"host_aten_copy_inclusive": 152.88930999999977, "host_expert_inclusive": 280.6477, "host_sync_inclusive": 134.09293000000002}, "kernel_count": 31588}, "sampling_2": {"host_wall_ms": 2.917, "device_task_sums_ms": {"other_device": 0.34586, "HCCL": 0.08487}, "host_inclusive_ms": {"host_aten_copy_inclusive": 1.1884100000000002, "host_sync_inclusive": 0.08254}, "kernel_count": 19}, "R13_mtp_layer": {"host_wall_ms": 16.5815, "device_task_sums_ms": {"other_device": 4.352049999999999, "HCCL": 0.70922}, "host_inclusive_ms": {"host_aten_copy_inclusive": 4.482430000000002, "host_expert_inclusive": 5.28517, "host_sync_inclusive": 2.4256499999999996}, "kernel_count": 775}, "R13_uds_send": {"host_wall_ms": 0.13925, "device_task_sums_ms": {}, "host_inclusive_ms": {}, "kernel_count": 0}}。
- accept3_0 R13_verify_step_1 共 414.357 ms。分项为 {"sampling_1": {"host_wall_ms": 5.832, "device_task_sums_ms": {"other_device": 1.7709900000000003, "HCCL": 1.1901400000000002}, "host_inclusive_ms": {"host_aten_copy_inclusive": 4.072339999999999, "host_sync_inclusive": 2.8618900000000003}, "kernel_count": 41}, "R13_target_43_layers": {"host_wall_ms": 396.46325, "device_task_sums_ms": {"other_device": 101.71823000000154, "HCCL": 39.31993999999999}, "host_inclusive_ms": {"host_aten_copy_inclusive": 165.25347, "host_expert_inclusive": 263.58425, "host_sync_inclusive": 144.47190000000003}, "kernel_count": 32206}, "sampling_2": {"host_wall_ms": 3.7875, "device_task_sums_ms": {"other_device": 0.35296000000000005, "HCCL": 0.81637}, "host_inclusive_ms": {"host_aten_copy_inclusive": 2.1228299999999996, "host_sync_inclusive": 0.08752}, "kernel_count": 19}, "R13_mtp_layer": {"host_wall_ms": 17.0925, "device_task_sums_ms": {"other_device": 4.347829999999997, "HCCL": 2.46645}, "host_inclusive_ms": {"host_aten_copy_inclusive": 5.531409999999999, "host_expert_inclusive": 4.28422, "host_sync_inclusive": 2.4288000000000003}, "kernel_count": 775}, "R13_uds_send": {"host_wall_ms": 0.1435, "device_task_sums_ms": {}, "host_inclusive_ms": {}, "kernel_count": 0}}。
- accept3_0 R13_verify_step_2 共 417.027 ms。分项为 {"sampling_1": {"host_wall_ms": 4.6815, "device_task_sums_ms": {"other_device": 1.6662499999999998, "HCCL": 0.11806}, "host_inclusive_ms": {"host_aten_copy_inclusive": 2.9959499999999997, "host_sync_inclusive": 0.08571000000000001}, "kernel_count": 10}, "R13_target_43_layers": {"host_wall_ms": 398.48, "device_task_sums_ms": {"other_device": 100.74157000000193, "HCCL": 28.12628999999999}, "host_inclusive_ms": {"host_aten_copy_inclusive": 159.15867, "host_expert_inclusive": 262.90864, "host_sync_inclusive": 132.50670999999997}, "kernel_count": 31618}, "sampling_2": {"host_wall_ms": 6.8695, "device_task_sums_ms": {"other_device": 1.8076800000000004, "HCCL": 0.91822}, "host_inclusive_ms": {"host_aten_copy_inclusive": 5.16256, "host_sync_inclusive": 1.91669}, "kernel_count": 56}, "R13_mtp_layer": {"host_wall_ms": 17.903, "device_task_sums_ms": {"other_device": 4.306539999999996, "HCCL": 6.024489999999999}, "host_inclusive_ms": {"host_aten_copy_inclusive": 9.638770000000001, "host_expert_inclusive": 2.3132800000000002, "host_sync_inclusive": 4.24165}, "kernel_count": 775}, "R13_uds_send": {"host_wall_ms": 0.13975, "device_task_sums_ms": {}, "host_inclusive_ms": {}, "kernel_count": 0}}。
- reject_0 R13_verify_step_0 共 469.126 ms。分项为 {"sampling_1": {"host_wall_ms": 5.4335, "device_task_sums_ms": {"other_device": 0.87819, "HCCL": 0.06899}, "host_inclusive_ms": {"host_aten_copy_inclusive": 2.7944999999999998, "host_sync_inclusive": 0.13126}, "kernel_count": 5}, "R13_target_43_layers": {"host_wall_ms": 432.643, "device_task_sums_ms": {"other_device": 102.43907000000112, "HCCL": 32.83241999999999}, "host_inclusive_ms": {"host_aten_copy_inclusive": 163.17787000000004, "host_expert_inclusive": 266.6811699999999, "host_sync_inclusive": 136.59258999999992}, "kernel_count": 32227}, "R13_rollback": {"host_wall_ms": 17.2105, "device_task_sums_ms": {"other_device": 0.2106800000000001}, "host_inclusive_ms": {"host_aten_copy_inclusive": 1.1338199999999998}, "kernel_count": 146}, "sampling_2": {"host_wall_ms": 3.93025, "device_task_sums_ms": {"other_device": 0.0526, "HCCL": 0.29883}, "host_inclusive_ms": {"host_aten_copy_inclusive": 0.97316, "host_sync_inclusive": 0.08073}, "kernel_count": 14}, "R13_mtp_layer": {"host_wall_ms": 18.15, "device_task_sums_ms": {"other_device": 3.196300000000001, "HCCL": 1.06944}, "host_inclusive_ms": {"host_aten_copy_inclusive": 4.034880000000001, "host_expert_inclusive": 1.6864400000000002, "host_sync_inclusive": 0.9461200000000001}, "kernel_count": 429}, "R13_uds_send": {"host_wall_ms": 0.177, "device_task_sums_ms": {}, "host_inclusive_ms": {}, "kernel_count": 0}}。

结束时 NPU 0–3 全部无进程。
