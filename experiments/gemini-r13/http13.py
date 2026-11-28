"""Loopback streaming client and TP4 worker supervisor for the R13 experiment."""
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
from urllib.request import Request,urlopen
import json,os,re,signal,subprocess,sys,threading,time
import transport
r=Path.cwd()
job=r/os.environ['R13_JOBNAME']
job.mkdir(exist_ok=False)
env=dict(os.environ,R13_JOB=str(job))
hist=r.parent/'gemini-r8/acceptance/results'
def fixture(n):return json.loads((hist/('boundE0.json' if n==125 else f'E0_{n}.json')).read_bytes())['prompt_ids']
trace=[]
profile_positions={}
class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            msg=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
            total=msg['count'];n=0
            while n<total:
                command=dict(action='begin' if not n else 'next',tokens=msg['prompt'] if not n else [],remaining=total-n,id=f"{msg['label']}-{n}",position=0)
                command['oracle']=msg['label'].startswith('eager_')
                ordinal=len(trace)-1
                if n and ordinal in profile_positions:command['profile']=profile_positions[ordinal]
                step=transport.call(job,command)
                trace.append(step)
                for token in step['tokens']:
                    self.wfile.write(('data: '+json.dumps({'token':token})+'\n\n').encode());self.wfile.flush()
                    n+=1
            self.wfile.write(b'data: [DONE]\n\n');self.wfile.flush()
        except Exception as exc:
            self.wfile.write(('data: '+json.dumps({'error':repr(exc)})+'\n\n').encode());self.wfile.flush()
    def log_message(self,*args):pass

def run_case(server,label,p,count):
    trace.clear()
    body=json.dumps(dict(label=label,prompt=p,count=count)).encode()
    t=time.perf_counter();times=[];tokens=[]
    with urlopen(Request(f'http://127.0.0.1:{server.server_port}/v1/completions',data=body),timeout=1800) as stream:
        for line in stream:
            line=line.decode().strip()
            if not line.startswith('data: '):continue
            if line=='data: [DONE]':break
            response=json.loads(line[6:])
            if 'error' in response:raise RuntimeError(response['error'])
            times.append(time.perf_counter()-t);tokens.append(response['token'])
    assert len(tokens)==count
    result=dict(label=label,prompt_len=len(p),tokens=tokens,ttft_s=times[0],tpot_s=(times[-1]-times[0])/(count-1),arrival=times,steps=trace.copy())
    (job/f'{label}.json').write_text(json.dumps(result))
    print(label,result['ttft_s'],result['tpot_s'],flush=True)
def run():
    with (job/'worker.log').open('w') as log:
        proc=subprocess.Popen([sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=4','../gemini-r12/bound.py','worker13.py'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        stop=threading.Event()
        def monitor():
            with (job/'hbm.jsonl').open('w') as f:
                while not stop.is_set():
                    raw=subprocess.check_output(['npu-smi','info']).decode()
                    used=list(map(int,re.findall(r'(\d+)\s*/\s*32768',raw)))[:4]
                    print(json.dumps([time.time(),used]),file=f,flush=True)
                    if max(used)>26800 and proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        (job/'memory_stop.txt').write_text(str(used));return
                    stop.wait(1)
        mon=threading.Thread(target=monitor,daemon=True);mon.start()
        try:
            t=time.monotonic()
            while len(list(job.glob('ready[0-3]')))!=4:
                if proc.poll() is not None or time.monotonic()-t>1500:raise RuntimeError('worker startup')
                time.sleep(.5)
            with HTTPServer(('127.0.0.1',0),Handler) as server:
                server_thread=threading.Thread(target=server.serve_forever,daemon=True);server_thread.start()
                mode=os.environ.get('R13_MATRIX','smoke')
                pairs=([(125,4,'smoke')] if mode=='smoke' else
                    [(512,50,'512'),(1024,50,'1024')] if mode=='screen' else
                    [(128,50,'128'),(512,50,'512'),(512,50,'repeat512'),(512,100,'512x100'),(1024,50,'1024'),(125,10,'125')])
                for n,k,name in pairs:
                    run_case(server,'warm_'+name,fixture(n),k)
                    run_case(server,'hot_'+name,fixture(n),k)
                if mode=='quality':
                    for row in json.loads((r.parent/'gemini-r11/eval_prompts.json').read_bytes()):
                        run_case(server,row['id'],row['prompt_ids'],64)
                    if env['R13_VARIANT']=='mtp':
                        transport.call(job,dict(action='hard_test',id='hard_125_20',tokens=fixture(125)))
                        for n,k in ((128,50),(512,100),(1024,50)):
                            run_case(server,f'eager_{n}',fixture(n),k)
                        from profile_cases13 import collect
                        collect(job,server,run_case,profile_positions,fixture)
                server.shutdown()
        finally:
            stop.set();mon.join(5)
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()
run()

