# builds the cover scene: terrain, wind, fuel and the cleared letters -> scene.npz, sahne.json
import sys,pathlib,json,base64
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np, torch
from src.sim.wildfire import WildfireSimulator, WildfireState
H,Wd,S=72,128,15
mask=np.zeros((H,Wd),bool)
def L(c):
    h,k=28,6; w={'-':9}.get(c,18); g=np.zeros((h,w),bool)
    if c=='F': g[:,:k]=1; g[:k]=1; g[11:17,:14]=1
    if c=='C': g[:,:k]=1; g[:k]=1; g[-k:]=1; g[0:2,0:2]=0; g[-2:,0:2]=0
    if c=='-': g[11:17]=1
    if c=='A': g[:,:k]=1; g[:,-k:]=1; g[:k]=1; g[14:20]=1; g[0:2,0:2]=0; g[0:2,-2:]=0
    if c=='N':
        g[:,:k]=1; g[:,-k:]=1
        for y in range(h):
            x=int(round(2+(y-3)*10/22)); g[y,max(0,min(x,12)):max(0,min(x,12))+7]=1
    return g
x=7
for c in "FC-NCA":
    g=L(c); mask[8:36,x:x+g.shape[1]]|=g; x+=g.shape[1]+3
panel=np.zeros_like(mask); panel[44:72,0:78]=True
sim=WildfireSimulator(); seed=int(sys.argv[1]) if len(sys.argv)>1 else 7
st=sim.generate_initial_state(H,Wd,1,seed=seed,n_ignitions=1)
z=st.static[0,0].numpy(); u=st.fuel.clamp_min(.45); f=torch.zeros_like(st.fire)
f[0,0,39:42,2:5]=.8
stat=st.static.clone(); stat[:,1]=.45; stat[:,2]=-.12; stat[:,3]=stat[:,3]*.8
cl=torch.tensor(mask|panel)[None,None]
s=WildfireState(stat,f*~cl,torch.where(cl,torch.zeros_like(u),u)); u0=s.fuel.clone()
np.savez('scene.npz',static=stat[0].numpy(),fire=s.fire[0].numpy(),fuel=s.fuel[0].numpy(),clear=(mask|panel))
q=lambda a,lo,hi:base64.b64encode(np.round((np.clip(a,lo,hi)-lo)/(hi-lo)*65535).astype('<u2').tobytes()).decode()
S=stat[0].numpy(); d=dict(w=Wd,h=H,ranges=[[0,1],[-1,1],[-1,1],[0,1]],static=[q(S[i],*r) for i,r in enumerate([(0,1),(-1,1),(-1,1),(0,1)])],fuel=q(s.fuel[0,0].numpy(),0,1),clear=base64.b64encode(np.packbits(mask|panel).tobytes()).decode(),ignite=[[39.5+.5,3.5]])
json.dump(d,open('sahne.json','w')); print(s.fuel.max(),S.min((1,2)),S.max((1,2)))
