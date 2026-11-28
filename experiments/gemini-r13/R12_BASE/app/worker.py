"""Four persistent ranks: CPU routed experts and NPU projections/routing."""
import json
import os
import time
import traceback
from datetime import timedelta

from settings import CACHE, RUN, atomic_json

# CANN tuning IPC must be isolated between ranks and worker launches.
work = CACHE / 'cann_workers' / ('rank' + os.environ['LOCAL_RANK'] + '_' + str(os.getpid()))
work.mkdir(parents=True, exist_ok=True)
os.environ['ASCEND_WORK_PATH'] = str(work)
os.environ.pop('CANN_KNOWLEDGE_BANK_PROCESS_NUM', None)

import torch
import torch_npu
import torch.distributed as dist
from legacy_reference import make_model, load_checkpoint
from runtime import initialize, forward_step


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.npu.set_device(rank)
    dist.init_process_group('hccl', timeout=timedelta(seconds=3600))
    with torch.inference_mode():
        handshake = torch.ones(1, device='npu')
        dist.all_reduce(handshake)
        torch.npu.synchronize()
    assert handshake.item() == 4
    model = make_model()
    load_checkpoint(model)
    initialize(model)
    atomic_json(RUN / f'rank{rank}.json', {
        'rank': rank, 'pid': os.getpid(), 'session': os.environ['KTV4_SESSION'],
        'context': model.max_seq_len, 'layers': len(model.layers),
        'routed_experts_device': str(model.layers[0].ffn.experts.w13.device),
        'gate_device': str(model.layers[0].ffn.gate.weight.device),
        'shared_expert_device': str(model.layers[0].ffn.shared_experts.w2.weight.device),
    })
    import select, transport
    listener=transport.open_listener(RUN,rank)
    previous = None
    command_file = RUN / 'command.json'
    while True:
        conn=None
        queued=json.loads(command_file.read_text()) if command_file.exists() else None
        if (not queued or queued['id']==previous) and select.select([listener],[],[],0.005)[0]:
            conn,_=listener.accept()
            command=transport.receive(conn)
            command['_uds']=True
        else:
            if not queued:continue
            command=queued
            if command['id']==previous:continue
            previous=command['id']
        dist.barrier()
        try:
            if command['action'] == 'ping':
                if rank == 0:
                    if conn: transport.send(conn,dict(id=command['id'],ready=True,tp=4,layers=len(model.layers),context=model.max_seq_len))
                    else: atomic_json(RUN / f'result_{previous}.json', {
                        'ready': True, 'tp': dist.get_world_size(),
                        'layers': len(model.layers), 'context': model.max_seq_len,
                    })
            elif command['action'] == 'forward':
                import r6_model
                import r6_profile
                r6_profile.before(command)
                reply=forward_step(model, command)
                if conn and rank==0:transport.send(conn,dict(reply,id=command["id"]))
                r6_profile.after()
                r6_model.record(command)
                if rank==0 and 'bound' in command['id']:
                    from torch._dynamo.utils import counters
                    with (RUN/'boundary.jsonl').open('a') as f:
                        f.write(json.dumps(dict(id=command['id'],position=command['position'],stats=dict(counters['stats'])))+'\n')
            else:
                raise ValueError('Unsupported worker action: ' + command['action'])
        except Exception:
            error = traceback.format_exc()
            print(error, flush=True)
            atomic_json(RUN / f'worker_error_rank{rank}.json', {'error': error, 'command': previous})
            if conn and rank==0:transport.send(conn,dict(id=command['id'],error=error))
            elif rank == 0:
                atomic_json(RUN / f'result_{previous}.json', {'error': error})
        finally:
            if conn:conn.close()

if __name__ == '__main__':
    main()
