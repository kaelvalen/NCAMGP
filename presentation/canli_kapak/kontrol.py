# runs the same rollout in PyTorch and in nca.wasm (node) and prints the largest difference
import sys,torch,numpy as np,subprocess,json
from agirlik import *
torch.manual_seed(1); path=sys.argv[1] if len(sys.argv)>1 else None
m=model(path); H,W=72,128
z=np.load('scene.npz') if path else None
if path: s,f,u=[torch.tensor(z[k])[None] for k in('static','fire','fuel')]
else: s=torch.rand(1,4,H,W);f=(torch.rand(1,1,H,W)>.97).float()*.8;u=torch.rand(1,1,H,W)
b=blob(m); print(b.size); b.tofile('/tmp/w.bin'); np.concatenate([x.numpy().astype('<f4').ravel() for x in(s,f,u)]).tofile('/tmp/s.bin')
with torch.no_grad(): F,U=m.rollout(s,f,u,int(sys.argv[2]) if len(sys.argv)>2 else 30)
subprocess.run(['node','run.js',str(F.shape[1])],check=True)
o=np.fromfile('/tmp/o.bin','<f4').reshape(2,-1); print('max diff fire',abs(o[0]-F[0,-1].numpy().ravel()).max(),'fuel',abs(o[1]-U[0,-1].numpy().ravel()).max(),'fire sum',o[0].sum(), 'esik farki',((o[0]>.08)!=(F[0,-1].numpy().ravel()>.08)).sum())
