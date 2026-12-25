# weights -> little-endian float32 blob in the order the page expects
import sys,pathlib,torch,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]))
from src.models.fc_nca_v2 import FuelConservingNCA8Fire
def model(path=None):
    m=FuelConservingNCA8Fire(4,6,(128,64),fire_eps=1e-2)
    if path:
        c=torch.load(path,map_location='cpu',weights_only=False); sd=c
        for k in ('model_state','model_state_dict','state_dict','model'):
            if isinstance(c,dict) and k in c: sd=c[k]; break
        m.load_state_dict(sd); print({k:v for k,v in c.items() if k in('epoch','seed','val_metrics','param_count')})
    return m.eval()
def blob(m):
    s=m.state_dict(); return np.concatenate([s[k].numpy().astype('<f4').ravel() for k in ('mlp.0.weight','mlp.0.bias','mlp.2.weight','mlp.2.bias','head.weight','head.bias','fire_kernels')])
