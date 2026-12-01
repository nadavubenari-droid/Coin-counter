import os,glob,json,numpy as np
exec(open('/home/claude/lab/video2_18b.py').read().split("out=sys.argv[2]")[0])
from collections import Counter
A=ort.InferenceSession('/home/claude/onnx/coin_all18b.onnx')
OUT='/home/claude/coin-counter/training/real19'; os.makedirs(OUT+'/images',exist_ok=True); os.makedirs(OUT+'/labels',exist_ok=True)
XD='/home/claude/coin-counter/training/crops/x'
CLI={'0.1':0,'0.5':1,'1':2,'2':3,'5':4,'10':5}
def save(name,im,boxes):
    W,H=im.size; im.save(f'{OUT}/images/{name}.jpg',quality=88)
    with open(f'{OUT}/labels/{name}.txt','w') as f:
        for d,x,y,r in boxes:
            if x-r<0 or y-r<0 or x+r>W or y+r>H: continue
            f.write(f"{CLI[d]} {x/W:.5f} {y/H:.5f} {2*r/W:.5f} {2*r/H:.5f}\n")
def probs(im,C):
    X=np.stack([np.asarray(crop(im,c),np.float32).transpose(2,0,1)/255 for c in C])
    g=lambda s:np.concatenate([sum(sm(s.run(None,{'x':np.ascontiguousarray(np.rot90(X[i:i+32],k,(2,3)))})[0]) for k in range(4))/4 for i in range(0,len(X),32)])
    return g(GK)[:,1],g(A)
# 1) the 46-coin photo
im=Image.open('/tmp/p19/coins46.jpg').convert('RGB'); C=tiled(im); G,P=probs(im,C)
keep=[i for i in range(len(C)) if G[i]<0.95 and P[i,6]<0.9]
TR={'0.1':24,'0.5':2,'1':15,'2':1,'5':2,'10':2}; slots=[d for d in TR for _ in range(TR[d])]
ri,ci=linear_sum_assignment(np.array([[-np.log(P[i,CL.index(d)]+1e-6) for d in slots] for i in keep]))
lab=[None]*len(keep)
for a_,b_ in zip(ri,ci): lab[a_]=slots[b_]
chg=[(CL[int(P[keep[a_],:6].argmax())],lab[a_]) for a_ in range(len(keep)) if CL[int(P[keep[a_],:6].argmax())]!=lab[a_]]
print('coins46',len(keep),Counter(lab),'changed by the count constraint:',chg)
assert len(keep)==46 and Counter(lab)==Counter({'0.1':24,'0.5':2,'1':15,'2':1,'5':2,'10':2})
save('p19_coins46',im,[(l,C[i]['x'],C[i]['y'],C[i]['r']) for l,i in zip(lab,keep)])
# 2) photos with no coins: empty labels + every candidate (even weak ones) as a "not a coin" close-up
_tiled=tiled
nx=0
for k,f in enumerate(sorted(glob.glob('/tmp/p19/neg*.jpg'))):
    im=Image.open(f).convert('RGB'); save(f'p19_neg{k+1}',im,[])
    W,H=im.size; k0=800/max(W,H); tw,th=round(W*k0),round(H*k0)
    cand=[dict(c,x=c['x']/k0,y=c['y']/k0,r=c['r']/k0) for c in det(np.asarray(im.resize((tw,th),Image.BOX))) if c['conf']>=0.1]
    cand+= [c for c in tiled(im)]
    seen=[]
    for c in cand:
        if any(np.hypot(q['x']-c['x'],q['y']-c['y'])<max(q['r'],c['r'])*.5 for q in seen): continue
        seen.append(c)
        for j,sc in enumerate([0.95,1,1.05]): crop(im,c,sc).save(f'{XD}/neg19_{k+1}_{len(seen)}_{j}.jpg',quality=92); nx+=1
print('negatives saved')

print('not-a-coin close-ups',nx)
# 3) video frames: the layout projected into each frame labels EVERY coin, also the ones the finder missed
VIDS=[('/tmp/vid5/f3',None),('/tmp/vid6/f3','/tmp/ref3.json'),('/tmp/vid7/f3','/tmp/ref4.json'),('/tmp/vid8/f3','/tmp/ref4.json'),('/tmp/vid9/f3','/tmp/ref5.json'),('/tmp/vid10/f3','/tmp/ref5.json')]
REF0=REF
tot=0; nfix=[0]; nskip=[0]
for vi,(vd,ref) in enumerate(VIDS):
    REF=REF0 if ref is None else [(d,tuple(p)) for d,p in json.load(open(ref))]
    RL=[d for d,_ in REF]; RP=np.array([p for _,p in REF],float); N=len(RP)
    n=0
    for f in sorted(glob.glob(vd+'/*.png')):
        fr=int(os.path.basename(f)[2:5])
        if fr%2: continue
        if vd in ('/tmp/vid8/f3','/tmp/vid10/f3') and fr>=26: continue      # kept back for the check
        im=Image.open(f).convert('RGB'); C=tiled(im)
        if len(C)<20: continue
        P=np.array([[c['x'],c['y']] for c in C]); rmed=np.median([c['r'] for c in C]); b=align(P,rmed)
        if b is None or len(b[1])<int(N*.85): continue
        _,a,bi,Q=b; R=np.full(N,np.nan); R[a]=[C[j]['r'] for j in bi]
        for i in range(N):
            if np.isnan(R[i]):
                m=np.array(a); dd=np.linalg.norm(Q[m]-Q[i],axis=1); R[i]=np.median(R[m[np.argsort(dd)[:3]]])
        # coins the finder missed: look again closely around where the layout puts them; if nothing coin-like is there, skip the frame
        arr=np.asarray(im); ok=True; X=Q.copy(); miss=set(range(N))-set(a.tolist())
        for i in miss:
            x0,y0,r0=Q[i][0],Q[i][1],R[i]
            if x0-r0<0 or y0-r0<0 or x0+r0>im.width or y0+r0>im.height: continue
            L=int(4*r0); xa,ya=int(max(0,x0-L)),int(max(0,y0-L)); xb,yb=int(min(im.width,x0+L)),int(min(im.height,y0+L))
            cs=[c for c in det(np.ascontiguousarray(arr[ya:yb,xa:xb]),thr=0.05) if 0.6<c['r']/r0<1.6]
            cs=[dict(c,x=c['x']+xa,y=c['y']+ya) for c in cs]
            cs=[c for c in cs if np.hypot(c['x']-x0,c['y']-y0)<2.2*r0 and all(np.hypot(c['x']-Q[j][0],c['y']-Q[j][1])>0.8*r0 for j in a)]
            if not cs: ok=False; break
            c=min(cs,key=lambda c:np.hypot(c['x']-x0,c['y']-y0)); X[i]=(c['x'],c['y']); R[i]=c['r']; nfix[0]+=1
        if not ok: nskip[0]+=1; continue
        save(f'p19_v{vi}_{fr:03d}',im,[(RL[i],X[i][0],X[i][1],R[i]) for i in range(N)]); n+=1
    print(vd,'frames',n); tot+=n
print('video frames',tot,'| missed coins found again',nfix[0],'| frames skipped',nskip[0])
