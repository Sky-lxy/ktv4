"""Render the recorded R13 evidence without estimating missing end-to-end data."""
from pathlib import Path
import json
r=Path(__file__).resolve().parent
s=json.loads((r/'summary13.json').read_bytes())
def get(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
out=['# 第十三轮 · KTV4 原生 MTP-1，节点二 TP4','',
'运行日期 2026-11-28。四卡使用 NPU 0–3、44 个 OpenMP 线程、分 rank NUMA membind、PASSIVE / INFINITE、关闭 prefill padding。R12 基线清单已逐文件校验，候选使用独立目录。','',
'## 主模型与草稿层内存','',
'草稿层使用检查点的 31 个 NPU 参数，各 rank 分别持有 64 个 CPU INT8 专家。已检查独立 embedding / head 的设备地址、head 的 FP32 dtype 以及所有专家字段。下表是静态整卡占用，单位 MiB。','',
'| 主模型驻留专家层数 | 草稿层 | NPU 0 | NPU 1 | NPU 2 | NPU 3 |','|---:|---|---:|---:|---:|---:|']
for label,desc,on in [('main_only',0,'关'),('with_draft',0,'开'),('resident_1',1,'开'),('resident_2',2,'开'),('resident_3',3,'开')]:
    out.append('| '+' | '.join(map(str,[desc,on,*s['static_mib'][label]]))+' |')
out+=['','rank 0 的 torch 分配量从 6697.28 增至 7634.25 MiB，增加 936.97 MiB。整卡占用与分配器统计口径不同。','',
'## 双 token 专家计算','',
'第 4 层 rank 0 的实权重，两个独立激活，各命中两个本地专家。输入使用构造路由。每种路径预热后执行 200 次，段首和段尾同步。输出误差比较两条路径的最终 FP16。','',
'| 两个 token 的共同专家数 | 两次单 token，ms | 合并一次，ms | 耗时变化 | 最大绝对差 |','|---:|---:|---:|---:|---:|']
for v in s['micro']:
    a,b=v['serial_ms'],v['pair_ms']
    out.append(f"| {v['overlap']} | {a:.3f} | {b:.3f} | {100*(b/a-1):+.1f}% | {v['max_abs']:.0f} |")
out+=['','## 回滚与图精度','',
'第一次整模型 125→20 对照，主模型用 R12 单 token 前向串行验证两枚输入。独立运行参考后重新 prefill，在 pos=126 首次完整状态检查时停下，前三个输出 ID 为 1148、6656、4497，与参考相同。四 rank 的最大状态误差为 3.28125–3.296875。','',
'另一组从同一份 post-prefill 状态分支，在 pos=126、130、134 主动执行并撤销第二枚 token，覆盖 ratio=4 与 128 压缩边界。直接比较同一已提交状态在试写前和撤销后的 43 层 KV/Compressor 及草稿环形缓存。']
for p in sorted(r.glob('fork_rank*.jsonl')):
    d=lines(p)
    out.append(f"- {p.stem} 三个边界的最大误差 {[x['max_abs'] for x in d if x['event']=='same_commit_undo']}，20 token 与本次单步对照一致为 {d[-1].get('match')}。")
out+=['','单层 GE 检查使用第 5 层实权重和已捕获输入，第二行由第一行移位构造，两行复用同一组 RoPE 表。以下比较双行图的中间输出、写入状态与两次独立单行 eager。','',
'| 位置 | 压缩触发 | 中间输出最大误差 | 完整写后状态最大误差 | 撤销后与独立单步的最大误差 |','|---:|---|---:|---:|---:|']
for pos,tag in [(533,'均无'),(638,'第二行'),(639,'第一行')]:
    a=[x for d in s['graph'] for x in d if x['pos']==pos and x['mode']=='ge']
    out.append('| '+ ' | '.join(map(str,[pos,tag,*[max(max(x[k]) for x in a) for k in ('output','cache','rollback')]]))+' |')
out+=['','中间输出指标含 packed 输入、专家 ID、权重和残差分量，尚未证明完整层输出达标。隔离复测中 pos=638 的四个被保护槽在四 rank 上与旧值完全一致。同一 eager 对照重复也出现差异，不能把跨运行差异全部归因于回滚或 GE。','',
'## HTTP 测量','',
'R12 历史 512→50 TTFT 13.427 s、TPOT 0.191684 s/token，属于上一轮。下表只收录本轮 HTTP 客户端收到完整输出的记录。TPOT 按首末 token 的到达间隔除以输出数减一。','',
'| 运行 | 请求 | TTFT，s | 有效 TPOT，s/token | tok/s | 接受步 / 验证步 | 草稿 prefill，ms |','|---|---|---:|---:|---:|---:|---:|']
for p in sorted(r.glob('*/*.json')):
    if not p.parent.joinpath('hbm.jsonl').exists():continue
    d=get(p)
    if 'steps' not in d:continue
    a=[x for x in d['steps'] if x['accepted'] is not None]
    out.append(f"| {p.parent.name} | {p.stem} | {d['ttft_s']:.3f} | {d['tpot_s']:.6f} | {1/d['tpot_s']:.3f} | {sum(x['accepted'] for x in a)}/{len(a)} | {d['steps'][0].get('draft_prefill_ms',0):.2f} |")
out+=['','## 验收范围','']
for p in sorted(r.glob('*/hbm.jsonl')):
    data=lines(p)
    nums=[x[1] for x in data if len(x[1])==4]
    if nums:out.append(f"- {p.parent.name} 已采样四卡最大 HBM 为 {[max(v[i] for v in nums) for i in range(4)]} MiB。")
out+=['','正式六组同批净加速、四档驻留层 1024 峰值筛选、20 题质量及连续 3 接受与 1 拒绝的 profiler 以对应完整记录为准。未完成的场景不计入验收。短请求只有一次热测，无法外推 512→50 或 1024→50 的稳态速度。','',
'远端原始数据位于节点二 ~/ds-v4-flash/experiments/gemini-r13/。浮点误差、逐 rank 回滚、显存、HTTP 到达时间与本轮进程清单均可从证据包复核。']
(r/'gptreport_13.md').write_text('\n'.join(out)+'\n')

