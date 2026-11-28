import os,sys
nodes=2*(3-int(os.environ['LOCAL_RANK']))
pair=f'{nodes},{nodes+1}'
policy=os.environ.get('R10_POLICY','membind')
os.execvp('numactl',['numactl','--cpunodebind='+pair,'--'+policy+'='+pair,sys.executable,*sys.argv[1:]])

