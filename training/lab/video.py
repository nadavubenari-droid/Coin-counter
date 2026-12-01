# blurry video of known coins -> per-frame test + labelled close-ups (labels from the known counts)
import numpy as np, json, glob, os, sys, itertools
from PIL import Image
from scipy.optimize import linear_sum_assignment
src=open('/home/claude/onnx/evU.py').read().split('T=dict')[0]; exec(src)   # det(): the new coin finder
import onnxruntime as ort
CLS=ort.InferenceSession('/home/claude/onnx/coin_all.onnx'); GK=ort.InferenceSession('/home/claude/onnx/coin_real.onnx')
TRUTH={'0.1':24,'0.5':2,'1':15,'2':1,'5':2,'10':2}; CL=['0.1','0.5','1','2','5','10','x']
def sm(L): E=np.exp(L-L.max(1,keepdims=True)); return E/E.sum(1,keepdims=True)
def tiled(im):
    W,H=im.size; k0=800/max(W,H); tw,th=round(W*k0),round(H*k0)
    found=[dict(c,x=c['x']/k0,y=c['y']/k0,r=c['r']/k0) for c in det(np.asarray(im.resize((tw,th),Image.BOX)))]
    k=min(2,max(W,H)/max(tw,th)); bw,bh=round(tw*k),round(th*k); big=np.asarray(im.resize((bw,bh),Image.BOX)); Tw,Th=int(np.ceil(bw*.6)),int(np.ceil(bh*.6))
    for ox in [0,bw-Tw]:
        for oy in [0,bh-Th]:
            for c in det(np.ascontiguousarray(big[oy:oy+Th,ox:ox+Tw])):
                cut=(c['x']-c['r']<2 and ox>0) or (c['y']-c['r']<2 and oy>0) or (c['x']+c['r']>Tw-2 and ox+Tw<bw) or (c['y']+c['r']>Th-2 and oy+Th<bh)
                if not cut: found.append(dict(c,x=(c['x']+ox)/k/k0,y=(c['y']+oy)/k/k0,r=c['r']/k/k0))
    found.sort(key=lambda c:-c['conf']); kept=[]
    for c in found:
        if not any(np.hypot(q['x']-c['x'],q['y']-c['y'])<max(q['r'],c['r'])*.5 for q in kept): kept.append(c)
    return [c for c in kept if c['conf']>=0.3]
def crop(im,c,s=1.0):
    R=c['r']*s*64/56; return im.crop((c['x']-R,c['y']-R,c['x']+R,c['y']+R)).resize((128,128),Image.BOX)
out=sys.argv[1] if len(sys.argv)>1 else None; rep=[]; saved=0
for f in sorted(glob.glob('/tmp/vid4/f3/*.png')):
    im=Image.open(f).convert('RGB'); C=tiled(im)
    if not C: continue
    X=np.stack([np.asarray(crop(im,c),np.float32).transpose(2,0,1)/255 for c in C])
    P=sum(sm(CLS.run(None,{'x':np.ascontiguousarray(np.rot90(X,k,(2,3)))})[0]) for k in range(4))/4
    G=sum(sm(GK.run(None,{'x':np.ascontiguousarray(np.rot90(X,k,(2,3)))})[0]) for k in range(4))/4
    keep=[i for i in range(len(C)) if G[i,1]<0.95]
    pred={d:0 for d in TRUTH}
    for i in keep:
        p=P[i,:6]; pred[CL[int(p.argmax())]]+=1
    errs=sum(abs(pred[d]-TRUTH[d]) for d in TRUTH)//1
    row={'frame':os.path.basename(f),'found':len(keep),'pred':pred,'diff':sum(abs(pred[d]-TRUTH[d]) for d in TRUTH)}
    if len(keep)==46 and out:
        slots=[d for d in TRUTH for _ in range(TRUTH[d])]
        cost=np.array([[-np.log(P[i,CL.index(d)]+1e-6) for d in slots] for i in keep])
        ri,ci=linear_sum_assignment(cost)
        conf=[P[keep[a],CL.index(slots[b])] for a,b in zip(ri,ci)]
        row['assigned_min_conf']=float(min(conf))
        for a,b in zip(ri,ci):
            d=slots[b]; c=C[keep[a]]; os.makedirs(f'{out}/{d}',exist_ok=True)
            for j,s in enumerate([0.95,1,1.05]):
                crop(im,c,s).save(f"{out}/{d}/vid1_{os.path.basename(f)[2:5]}_{a}_{j}.jpg",quality=92); saved+=1
    rep.append(row)
for r in rep: print(r['frame'],'found',r['found'],'count errors',r['diff'],r.get('assigned_min_conf',''))
ok=sum(1 for r in rep if r['found']==46); exact=sum(1 for r in rep if r['diff']==0)
print('frames',len(rep),'| all 46 found:',ok,'| counts exactly right:',exact,'| crops saved',saved)
