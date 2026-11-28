from pathlib import Path
import os
import numpy as np
active=False
handles=[]
folder=Path(__file__).resolve().parents[2]/'layers'
def save(i,x):
    if os.environ['LOCAL_RANK']=='0':
        arr=x[:, -1:].detach().float().cpu().numpy()
        np.save(folder/(key+'-L'+str(i)+'.npy'),arr)
def hook(i):
    def record(mod,args,out):
        if not isinstance(out,tuple):save(i,out)
    return record
def begin(command,model):
    global active,key
    key=command['id']
    label,step=key.rsplit('-',1)
    active=label.startswith('capture') and (step in ('0','1') or ('1024' in label and step in ('5','6')))
    active=active or (label.startswith('localcheck') and step in ('1','3','5','6'))
    if active:
        for i,l in enumerate(model.layers):handles.append(l.register_forward_hook(hook(i)))
def end():
    global active
    while handles:handles.pop().remove()
    active=False
