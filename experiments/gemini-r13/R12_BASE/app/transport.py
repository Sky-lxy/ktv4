import json
import socket
from pathlib import Path

def open_listener(run,rank):
    path=Path(run)/f'worker{rank}.sock'
    path.unlink(missing_ok=True)
    sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    sock.bind(str(path))
    path.chmod(0o600)
    sock.listen(4)
    return sock

def receive(sock):
    with sock.makefile('rb') as stream:
        return json.loads(stream.readline(1024*1024))
def send(sock,value):
    sock.sendall(json.dumps(value).encode()+b'\n')
def call(run,msg):
    sockets=[]
    try:
        for rank in range(4):
            sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
            sockets.append(sock)
            sock.settimeout(1150 if msg.get('position',0)==0 or msg['id'].startswith('localcheck_') else 300)
            sock.connect(str(Path(run)/f'worker{rank}.sock'))
            send(sock,msg)
        response=receive(sockets[0])
        if response.get('id')!=msg['id'] or 'error' in response:raise RuntimeError(response)
        return response
    finally:
        for sock in sockets:sock.close()
