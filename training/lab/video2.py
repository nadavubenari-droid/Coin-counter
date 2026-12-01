# video of coins laid out in same-type groups + reference layout -> per-coin labels by aligning the layout to each frame
import numpy as np, glob, os, sys, cv2
from PIL import Image
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
exec(open('/home/claude/lab/video.py').read().split("out=sys.argv")[0])
REF=[('0.1',p) for p in [(415,158),(493,161),(425,235),(503,236)]]+[('2',(180,298))]+\
 [('1',p) for p in [(177,533),(188,596),(128,623),(190,777),(250,752),(200,842),(262,817),(210,907),(280,877),(222,970),(286,941),(240,1032),(302,1006),(267,1093),(327,1066)]]+\
 [('5',p) for p in [(456,738),(542,735)]]+[('0.5',p) for p in [(555,942),(645,967)]]+[('10',p) for p in [(518,1121),(605,1122)]]+\
 [('0.1',p) for p in [(826,258),(898,278),(836,330),(908,352),(815,403),(892,424),(817,480),(893,500),(819,555),(897,577),(853,702),(932,706),(850,779),(930,783),(833,855),(920,859),(826,932),(905,937),(822,1012),(901,1014)]]
import json
if os.environ.get('REF'): REF=[(d,tuple(p)) for d,p in json.load(open(os.environ['REF']))]; TRUTH={d:sum(1 for q,_ in REF if q==d) for d in ['0.1','0.5','1','2','5','10']}
RL=[d for d,_ in REF]; RP=np.array([p for _,p in REF],float); N=len(RP)
def match(A,B,tol):          # one-to-one nearest within tol
    D=np.linalg.norm(A[:,None]-B[None],axis=2); r,c=linear_sum_assignment(D); k=D[r,c]<tol; return r[k],c[k],D[r,c][k]
def align(P,rmed):
    best=None; Pc=P.mean(0); s0=np.sqrt(np.trace(np.cov(P.T))/np.trace(np.cov(RP.T)))
    for ang in np.radians(np.arange(0,360,10)):
        for s in [s0*.85,s0,s0*1.15]:
            R=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])*s
            Q=(RP-RP.mean(0))@R.T+Pc; H=None
            for it in range(12):
                tol=rmed*(2.5 if it<4 else 1.2 if it<8 else 0.7)
                a,b,_=match(Q,P,tol)
                if len(a)<8: break
                H,_=cv2.findHomography(RP[a],P[b],cv2.RANSAC,rmed*0.8) if it>=4 else (cv2.estimateAffine2D(RP[a],P[b])[0],None)
                if H is None: break
                if H.shape[0]==2: H=np.vstack([H,[0,0,1]])
                Q=cv2.perspectiveTransform(RP[None].astype(np.float32),H)[0]
            if H is None: continue
            a,b,d=match(Q,P,rmed*0.6); sc=len(a)-d.sum()/rmed*0.3
            if best is None or sc>best[0]: best=(sc,a,b,Q)
    return best
out=sys.argv[2] if len(sys.argv)>2 else None; tot=0; rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/*.png')):
    im=Image.open(f).convert('RGB'); C=tiled(im)
    if len(C)<20: continue
    P=np.array([[c['x'],c['y']] for c in C]); rmed=np.median([c['r'] for c in C])
    b=align(P,rmed)
    if b is None: continue
    _,a,bi,Q=b
    X=np.stack([np.asarray(crop(im,c),np.float32).transpose(2,0,1)/255 for c in C])
    Pr=sum(sm(CLS.run(None,{'x':np.ascontiguousarray(np.rot90(X,k,(2,3)))})[0]) for k in range(4))/4
    G=sum(sm(GK.run(None,{'x':np.ascontiguousarray(np.rot90(X,k,(2,3)))})[0]) for k in range(4))/4
    keep=G[:,1]<0.95; pred={d:0 for d in TRUTH}
    for i in np.where(keep)[0]: pred[CL[int(Pr[i,:6].argmax())]]+=1
    agree=np.mean([CL[int(Pr[j,:6].argmax())]==RL[i] for i,j in zip(a,bi)])
    ok=len(a)>=int(N*.85)
    rows.append((os.path.basename(f),len(C),len(a),round(agree,2),sum(abs(pred[d]-TRUTH[d]) for d in TRUTH),int(keep.sum())))
    if ok and out:
        for i,j in zip(a,bi):
            c=C[j]; os.makedirs(f'{out}/{RL[i]}',exist_ok=True)
            for k,sc_ in enumerate([0.95,1,1.05]): crop(im,c,sc_).save(f'{out}/{RL[i]}/{os.environ.get('TAG','vid2')}_{os.path.basename(f)[2:5]}_{i}_{k}.jpg',quality=92); tot+=1
        if os.path.basename(f) in ('f_010.png','f_030.png'):
            im2=im.copy(); from PIL import ImageDraw; dr=ImageDraw.Draw(im2)
            for i,j in zip(a,bi):
                c=C[j]; dr.ellipse((c['x']-c['r'],c['y']-c['r'],c['x']+c['r'],c['y']+c['r']),outline='lime',width=3); dr.text((c['x']-8,c['y']-6),RL[i],fill='red')
            im2.save(f'{out}/check_{os.path.basename(f)[:-4]}.jpg')
print('frame, detected, matched to layout, model agrees with true label, system count errors, system kept')
for r in rows: print(*r)
print('crops',tot,'| frames used',sum(1 for r in rows if r[2]>=int(N*.85)),'/',len(rows))
