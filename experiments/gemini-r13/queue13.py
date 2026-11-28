"""Serial R13 measurements with per-job isolation and explicit completion state."""
import fcntl,json,os,subprocess,time
from pathlib import Path
r=Path(__file__).resolve().parent
os.chdir(r)
lock=open('matrix.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def status(**kw):
    Path('queue_state.tmp').write_text(json.dumps(dict(time=time.time(),**kw)))
    Path('queue_state.tmp').replace('queue_state.json')
def launch(label,layers,mode):
    status(job=label,phase='running',resident=layers)
    if (r/label).exists():raise RuntimeError('existing job '+label)
    env=dict(os.environ,R13_VARIANT='mtp',R13_JOBNAME=label,R10_LAYERS=str(layers),R13_MATRIX=mode)
    with open(label+'.log','w') as f:
        ret=subprocess.run(['bash','run_http.sh'],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    if ret!=0 and not (r/label/'memory_stop.txt').exists():raise RuntimeError(f'{label} rc {ret}')
    return ret
try:
    while not (r/'baseline_formal/q20.json').exists():
        if subprocess.run(['pgrep','-f','^python -u http13.py$'],stdout=subprocess.DEVNULL).returncode!=0:
            raise RuntimeError('baseline stopped before q20')
        status(phase='baseline',job='baseline_formal')
        time.sleep(15)
    while subprocess.run(['pgrep','-f','^python -u http13.py$'],stdout=subprocess.DEVNULL).returncode==0:time.sleep(2)
    rows=[]
    for layers in (1,2,3,0):
        label=f'screen_{layers}'
        ret=launch(label,layers,'screen')
        job=r/label
        peak=max(max(json.loads(line)[1]) for line in (job/'hbm.jsonl').read_text().splitlines())
        tpot=None if ret else json.loads((job/'hot_512.json').read_bytes())['tpot_s']
        rows.append(dict(label=label,layers=layers,tpot=tpot,peak=peak,completed=not ret))
        Path('residency13.json').write_text(json.dumps(rows,indent=2))
    best=min((row for row in rows if row['completed'] and row['peak']<=27000),key=lambda row:row['tpot'])
    Path('selected13.json').write_text(json.dumps(best,indent=2))
    launch('mtp_formal',best['layers'],'quality')
    status(phase='matrix_complete',job='mtp_formal',selected=best)
except Exception as exc:
    status(phase='error',message=repr(exc))
    raise

