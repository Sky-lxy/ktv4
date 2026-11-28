from pathlib import Path
import json
r=Path(__file__).resolve().parent
get=lambda p:json.loads(p.read_bytes())
p=r/'gptreport_13.md'
body=p.read_text().split('\n## 正式同批对照')[0]
out=['','## 正式同批对照','']
base='baseline_formal'; cand='mtp_formal'
data=get(r/'matrix13.json')
if (r/'queue_state.json').exists():out+=['采集状态为 `'+get(r/'queue_state.json')['phase']+'`。','']
out+=['| 请求 | R12 TTFT / TPOT，s | R13 TTFT / TPOT，s | 有效 tok/s | 解码加速比 | 验证步，ms | 接受率 | token/步 | 草稿 prefill，ms |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for label in ['hot_128','hot_512','hot_repeat512','hot_512x100','hot_1024','hot_125']:
    def find(name):return data.get(name,{}).get('cases',{}).get(label)
    a,b=find(base),find(cand)
    def pair(x):return f"{x['ttft_s']:.3f} / {x['effective_tpot']:.6f}" if x else '待测'
    vals=[label,pair(a),pair(b)]
    vals+=[f"{b['tok_s']:.3f}",f"{a['effective_tpot']/b['effective_tpot']:.3f}×" if a else '待测',f"{b['mean_verify_ms']:.2f}",f"{b['accept_rate']:.1%}",f"{b['tokens_per_verify']:.3f}",f"{b['draft_prefill_ms']:.2f}"] if b else ['—']*6
    out.append('| '+' | '.join(vals)+' |')
if (r/'residency13.json').exists():
    out+=['','主模型不同驻留层数使用独立进程测量。','',
          '| 驻留层数 | 512→50 TPOT，s/token | 1024→50 完整结束 | 全流程最高采样 HBM，MiB |','|---:|---:|---|---:|']
    for x in get(r/'residency13.json'):
        out.append(f"| {x['layers']} | {x['tpot'] if x['tpot'] is not None else '未完成'} | {x['completed']} | {x['peak']} |")
if (r/'selected13.json').exists():out+=['',f"正式候选使用 {get(r/'selected13.json')['layers']} 层主模型专家驻留。"]
out+=['','### 每组请求的收益与代价','',
      '每组各取一次独立预热后的 HTTP 请求。下表按实际发送的 token 计算，最后一步受输出长度限制时只计已发送的 token。草稿 prefill 是首 token 路径中的一个子区间，TTFT 差还包括同次运行的其他变化。','',
      '| 输入→输出 | TTFT 变化，s | TPOT 变化 | 两组完整输出 ID 相同 | 主模型双 token 验证，ms/步 | 接受时草稿 T=2，ms/步 | 拒绝时草稿 T=1，ms/步 |',
      '|---|---:|---:|---|---:|---:|---:|']
for label in ('hot_128','hot_512','hot_repeat512','hot_512x100','hot_1024','hot_125'):
    files=[r/name/(label+'.json') for name in (base,cand)]
    if not all(f.exists() for f in files):continue
    old,new=map(get,files)
    steps=new['steps'][1:]
    def phase_mean(field,expected=None):
        values=[s[field] for s in steps if field in s and (expected is None or s['accepted']==expected)]
        return f'{sum(values)/len(values):.2f}' if values else '—'
    out.append(f"| {new['prompt_len']}→{len(new['tokens'])}"+('（重复）' if 'repeat' in label else '')+
               f" | {new['ttft_s']-old['ttft_s']:+.3f} | {new['tpot_s']/old['tpot_s']-1:+.2%} | "+
               ('是' if new['tokens']==old['tokens'] else '否')+
               f" | {phase_mean('target_ms')} | {phase_mean('draft_ms',True)} | {phase_mean('draft_ms',False)} |")
a0=r/base/'hot_125.json';b0=r/'smoke_mtp1/hot_smoke.json'
if a0.exists() and b0.exists():
    aa,bb=get(a0),get(b0)
    clipped=(aa['arrival'][3]-aa['arrival'][0])/3
    out+=['',f"同一 125-token 输入，R12 的 10-token 请求取前四枚，R13 早期短测请求生成四枚。四枚 ID 一致为 {aa['tokens'][:4]==bb['tokens']}。首枚到第四枚的平均间隔分别为 {clipped:.6f} 与 {bb['tpot_s']:.6f} 秒/token。请求的输出上限不同，此处只比较前三个间隔。"]
q=r/'quality13.json'
if q.exists():
    val=get(q);out+=['','## 20 题自由生成','',
        '| 类别 | 题数 | 逐请求平均接受率 | token/验证步 | 有效 tok/s | 全序列相同题数 | 逐位置 ID 一致率 | 答案正确 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for group,x in val['categories'].items():
        out.append(f"| {group} | {x['questions']} | {x['mean_request_acceptance']:.1%} | {x['tokens_per_step']:.3f} | {x['effective_tok_s']:.3f} | {x['exact']} | {x['positional_agreement']:.1%} | {x['correct'] if x['correct'] is not None else '—'} |")
    for group,x in val['categories'].items():
        if x.get('baseline_correct') is not None:
            out+=['',f"{group} 的同批 R12 答案正确 {x['baseline_correct']}/{x['questions']}，R13 正确 {x['correct']}/{x['questions']}。"]
    for div in val['divergences']:
        out+=['',f"**{div['id']}** 首次分叉在第 {div['first_different_token']+1} 个输出 token。",'',div['prompt'],'','R12 原文','','```text',div['reference'],'```','','R13 原文','','```text',div['candidate'],'```']
if (r/cand).exists():
    out+=['','## 原生双 token 压缩边界','']
    if not list((r/cand).glob('ge_hard_rank*.json')):out+=['四 rank 原生强制拒绝结果待采集。']
    for p0 in sorted((r/cand).glob('ge_hard_rank*.json')):
        val=get(p0);out+=['- '+p0.stem+' 20 token 一致为 '+str(val['match'])+'。位置与误差为 '+str([(x['pos'],x['max_abs']) for x in val['checks']])+'。']
    for p0 in sorted((r/cand).glob('ge_reject_isolation_rank*.json')):
        vals=get(p0)
        out.append(f"- {p0.stem} 固定同一已提交前缀，重复同一草稿与替换被拒草稿的最大状态误差分别为 "+
                   '、'.join(f"pos={v['pos']} ({v['trials'][0]['max_abs']:.6g}, {v['trials'][1]['max_abs']:.6g})" for v in vals)+'。')
    for p0 in sorted((r/cand).glob('layer_hidden_rank*.json')):
        for row in get(p0):
            out.append(f"- {p0.stem}，层 {row['layer']}，位置 {row['pos']}，两行完整 hidden 的最大绝对误差 {row['ge_vs_eager_per_token']}，eager 重复误差 {row['eager_repeat_max_abs']}，验收 {row['passed']}。")
    out+=['','串行验证器接受率及自由生成一致性','']
    if not list((r/cand).glob('eager_*.json')):out+=['三组串行验证结果待采集。']
    for n,k,label in [(128,50,'hot_128'),(512,100,'hot_512x100'),(1024,50,'hot_1024')]:
        f=r/cand/f'eager_{n}.json';bf=r/base/(label+'.json')
        if f.exists() and bf.exists():
            d=get(f);steps=d['steps'][1:];ids=d['tokens'];ref=get(bf)['tokens']
            out.append(f"- {n}→{k} 接受率 {sum(x['accepted'] for x in steps)/len(steps):.2%}，逐位置一致率 {sum(a==b for a,b in zip(ids,ref))/len(ids):.2%}。")
pr=r/'profiler13.json'
if pr.exists():
    out+=['','## Rank 0 Profiler','','各主机区间报告墙钟时间，设备任务按各自时长累计。重叠任务的累计值不能直接与墙钟相加。','']
    r12_profile=r.parent/'gemini-r12/prof_final.json'
    if r12_profile.is_file():
        records=get(r12_profile)
        out+=['R12 上轮 rank 0 单 token 参考（位置 / 墙钟）为 '+
              '、'.join(f"{item['pos']} / {item['ms']:.2f} ms" for item in records)+'。','']
    out+=['| 实采步骤 | 总墙钟，ms | 主模型，ms | 草稿，ms | 回滚，ms | UDS 发送，ms | 其他主机时间，ms |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for x in get(pr):
        def wall(tag):
            d=x['spans'].get('R13_'+tag)
            return f"{d['host_wall_ms']:.2f}" if d else '—'
        out+=['| '+' | '.join([x['phase']+' '+x['name'],f"{x['total_ms']:.2f}",wall('target_43_layers'),
            wall('mtp_layer'),wall('rollback'),wall('uds_send'),f"{x['other_host_ms']:.2f}"])+' |']
    out+=['','采样位于主模型与草稿区间内部。以下明细中的设备任务按时间窗归属，子区间与父区间重复覆盖。','']
    for x in get(pr):
        out+=['- '+x['phase']+' '+x['name']+f" 共 {x['total_ms']:.3f} ms。分项为 "+json.dumps(x['spans'],ensure_ascii=False)+'。']
if (r/'closure_cards.txt').exists():
    txt=(r/'closure_cards.txt').read_text()
    out+=['','结束时 NPU 0–3 全部无进程。' if all(f'No running processes found in NPU {i} ' in txt for i in range(4)) else '结束时卡状态见 closure_cards.txt。']
comparison_keys=['hot_128','hot_512','hot_repeat512','hot_512x100','hot_1024','hot_125']
base_metrics=data.get(base,{}).get('cases',{})
candidate_metrics=data.get(cand,{}).get('cases',{})
done=[k for k in comparison_keys if k in base_metrics and k in candidate_metrics]
if done:
    faster=sum(candidate_metrics[k]['effective_tpot']<base_metrics[k]['effective_tpot'] for k in done)
    first_slower=sum(candidate_metrics[k]['ttft_s']>base_metrics[k]['ttft_s'] for k in done)
    identical=sum(candidate_metrics[k].get('exact_ids') is True for k in done)
    note=[f'同批热态请求已完成 {len(done)}/6 组。R13 有 {faster} 组 TPOT 降低，{first_slower} 组 TTFT 增加，{identical} 组的全部输出 token 与 R12 一致。']
    if q.exists():
        cats=get(q)['categories']
        nq=sum(x['questions'] for x in cats.values())
        eq=sum(x['exact'] for x in cats.values())
        note.append(f'质量集已完成 {nq}/20 题，其中 {eq} 题的 64 个输出 token 全部与 R12 相同。')
    hard=[get(f) for f in (r/cand).glob('ge_hard_rank*.json')]
    layer=[get(f) for f in (r/cand).glob('layer_hidden_rank*.json')]
    if len(hard)==4:note.append(f"原生双 token 路径通过强制回滚门限的 rank 数为 {sum(x['passed'] for x in hard)}/4。")
    if len(layer)==4 and all(len(group)==3 for group in layer):
        note.append(f"单层真实 hidden 与因果性检查通过 {sum(x['passed'] for group in layer for x in group)}/12。")
    if (hard and any(not x['passed'] for x in hard)) or (layer and any(not x['passed'] for group in layer for x in group)):
        note.append('严格数值验收未通过，继续使用 R12_BASE。')
    elif len(hard)<4 or len(layer)<4:note.append('原生双 token 严格数值验收待完成。')
    if all(k in done for k in ('hot_512','hot_1024')):
        a,b=[candidate_metrics[k] for k in ('hot_512','hot_1024')]
        note+=['\n\n'+f"512→50 每个验证步耗时 {a['mean_verify_ms']:.1f} ms，实际发出 {a['tokens_per_verify']:.2f} token。"+
               f"1024→50 每步耗时 {b['mean_verify_ms']:.1f} ms，草稿接受率降至 {b['accept_rate']:.2%}，每步只发出 {b['tokens_per_verify']:.2f} token。"+
               '接受率下降使一次双 token 验证的成本分摊到更少的输出上。']
    if hard and any(not x['passed'] for x in hard):
        note+=['\n\n强制拒绝后的缓存与单步参考超过容差。固定前缀的重复验证也有差异，因此现有数据无法将输出分叉归因于单一数值误差或排除回滚影响。']
    title,rest=body.split('\n',1)
    body=title+'\n\n'+''.join(note)+'\n'+rest
p.write_text(body+'\n'.join(out)+'\n')

