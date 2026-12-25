# checkpoint + nca.wasm -> model.json, which the page loads
import sys,json,base64; from agirlik import *
m=model(sys.argv[1] if len(sys.argv)>1 else None)
json.dump(dict(model='FC-NCA + 8-fire',params=16144,weights=base64.b64encode(blob(m).tobytes()).decode(),wasm=base64.b64encode(open('nca.wasm','rb').read()).decode()),open('model.json','w'))
