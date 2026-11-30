import os
import json,sys,numpy as np
sys.argv=[sys.argv[0]]+sys.argv[1:];D=sys.argv[1]
src=open('/home/claude/onnx/ev16.py').read().split('T=dict')[0];exec(src)
from PIL import Image
man=json.load(open(D+'/manifest.json'));out={}
for m in man:
    W,H=map(int,open(f"{D}/s{m['id']}.dim").read().split());im=Image.frombytes('RGBA',(W,H),open(f"{D}/s{m['id']}.raw",'rb').read()).convert('RGB')
    k0=800/max(W,H);tw,th=round(W*k0),round(H*k0);found=[dict(c) for c in det(np.asarray(im.resize((tw,th),Image.BOX)))]
    k=min(2,max(W,H)/max(tw,th)) if not os.environ.get("NOTILE") else 1
    if k>=1.3:
        bw,bh=round(tw*k),round(th*k);big=np.asarray(im.resize((bw,bh),Image.BOX));Tw,Th=int(np.ceil(bw*.6)),int(np.ceil(bh*.6))
        for ox in [0,bw-Tw]:
            for oy in [0,bh-Th]:
                for c in det(np.ascontiguousarray(big[oy:oy+Th,ox:ox+Tw])):
                    cut=(c['x']-c['r']<2 and ox>0) or (c['y']-c['r']<2 and oy>0) or (c['x']+c['r']>Tw-2 and ox+Tw<bw) or (c['y']+c['r']>Th-2 and oy+Th<bh)
                    if not cut: found.append(dict(c,x=(c['x']+ox)/k,y=(c['y']+oy)/k,r=c['r']/k))
    found.sort(key=lambda c:-c['conf']);kept=[]
    for c in found:
        if not any(np.hypot(q['x']-c['x'],q['y']-c['y'])<max(q['r'],c['r'])*.5 for q in kept): kept.append(c)
    out[m['id']]=[{a:(float(b) if not isinstance(b,str) else b) for a,b in c.items()} for c in kept]
json.dump(out,open(D+'/yolo.json','w'))
