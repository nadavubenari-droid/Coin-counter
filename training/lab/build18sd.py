# 28 coin-free photos + 5 single-type coin photos -> close-ups for the coin-type model, and YOLO labels for later
import glob,os,numpy as np
from collections import Counter
exec(open('/home/claude/lab/video19.py').read().split("out=sys.argv")[0])
A=ort.InferenceSession('/home/claude/onnx/coin_all18s.onnx')
CR='/home/claude/coin-counter/training/crops'; R19='/home/claude/coin-counter/training/real19'
HOLD={'n05','n10','n15','n20','n25','n27'}           # kept back for a fair check
CLI={'0.1':0,'0.5':1,'1':2,'2':3,'5':4,'10':5}
def probs(im,C):
    X=np.stack([np.asarray(crop(im,c),np.float32).transpose(2,0,1)/255 for c in C])
    g=lambda m:np.concatenate([sum(sm(m.run(None,{'x':np.ascontiguousarray(np.rot90(X[i:i+32],k,(2,3)))})[0]) for k in range(4))/4 for i in range(0,len(X),32)])
    return g(GK)[:,1],g(A)
def cands(im):
    W,H=im.size; k0=800/max(W,H); tw,th=round(W*k0),round(H*k0)
    out=[dict(c,x=c['x']/k0,y=c['y']/k0,r=c['r']/k0) for c in det(np.asarray(im.resize((tw,th),Image.BOX)),thr=0.1)]+tiled(im)
    seen=[]
    for c in sorted(out,key=lambda c:-c['conf']):
        if not any(np.hypot(q['x']-c['x'],q['y']-c['y'])<max(q['r'],c['r'])*.5 for q in seen): seen.append(c)
    return seen
nx=0; base=0
for f in sorted(glob.glob('/tmp/neg28/*.jpg')):
    b=os.path.basename(f)[:-4]; im=Image.open(f).convert('RGB'); C=cands(im)
    if b in HOLD: continue
    im.save(f'{R19}/images/p20_{b}.jpg',quality=88); open(f'{R19}/labels/p20_{b}.txt','w').write('')
    for i,c in enumerate(C):
        for j,sc in enumerate([0.95,1,1.05]): crop(im,c,sc).save(f'{CR}/x/neg20_{b}_{i}_{j}.jpg',quality=92); nx+=1
print('not-a-coin close-ups',nx)
TR={'c10':('10',34),'c5':('5',13),'c0.5':('0.5',23),'c0.1':('0.1',41),'c1':('1',31)}
for f in sorted(glob.glob('/tmp/coins5/*.jpg')):
    b=os.path.basename(f)[:-4]; d,n=TR[b]; im=Image.open(f).convert('RGB'); C=tiled(im)
    G,P=probs(im,C)
    # the true count is known: keep the n circles most likely to be coins
    score=[(P[i,6]+(0.5 if G[i]>=0.95 else 0)) for i in range(len(C))]
    keep=sorted(range(len(C)),key=lambda i:score[i])[:n]
    said=Counter(CL[int(P[i,:6].argmax())] for i in keep)
    print(b,'found',len(C),'kept',len(keep),'of',n,'| current model says',dict(said))
    W,H=im.size
    im.save(f'{R19}/images/p20_{b}.jpg',quality=90)
    with open(f'{R19}/labels/p20_{b}.txt','w') as fh:
        for i in keep:
            c=C[i]; fh.write(f"{CLI[d]} {c['x']/W:.5f} {c['y']/H:.5f} {2*c['r']/W:.5f} {2*c['r']/H:.5f}\n")
            for j,sc in enumerate([0.9,0.95,1,1.05,1.1]): crop(im,c,sc).save(f'{CR}/{d}/pic20_{b}_{i}_{j}.jpg',quality=92)
    for i in set(range(len(C)))-set(keep):
        crop(im,C[i]).save(f'/tmp/coins5/extra_{b}_{i}.jpg')
