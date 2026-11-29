import json,glob,numpy as np,os,sys,random
from sklearn.neural_network import MLPClassifier
random.seed(0);np.random.seed(0)
def load(split):
    X,Y,meta=[],[],[]
    for fj in sorted(glob.glob(f'feat/{split}_*.json')):
        for it in json.load(open(fj)):
            W,H=it['w'],it['h'];gt=[]
            for l in open(it['name'].replace('images','labels').replace('.jpg','.txt')):
                c,x,y,bw,bh=map(float,l.split());gt.append((int(c),x*W,y*H,(bw*W+bh*H)/4))
            for row in it['c']:
                x,y,r=row[:3];f=row[3:];lab=0;amb=False
                for c,gx,gy,gr in gt:
                    d=np.hypot(x-gx,y-gy)
                    if d<0.3*gr and 0.75<r/gr<1.33: lab=c+1;break
                    if d<0.6*gr: amb=True
                if lab==0 and amb: lab=-1
                X.append(f);Y.append(lab);meta.append((it['name'],x,y,r,len(gt)))
    return np.array(X,np.float32),np.array(Y),meta
X,Y,M=load('train');print('train cands',len(Y),'pos',(Y>0).sum(),'amb',(Y<0).sum())
keep=(Y>0)|((Y==0)&(np.random.rand(len(Y))<0.12))
Xt,Yt=X[keep],Y[keep];print('used',len(Yt),np.bincount(Yt))
mu=Xt.mean(0);sd=Xt.std(0)+1e-6
clf=MLPClassifier(hidden_layer_sizes=(64,32),alpha=1e-3,max_iter=300,early_stopping=True,random_state=0)
clf.fit((Xt-mu)/sd,Yt);print('train acc',clf.score((Xt-mu)/sd,Yt))
json.dump({'mu':mu.tolist(),'sd':sd.tolist(),'W':[w.flatten().tolist() for w in clf.coefs_],'b':[b.tolist() for b in clf.intercepts_],'classes':clf.classes_.tolist()},open('mlp.json','w'))
# eval on val with NMS like the app
Xv,Yv,Mv=load('val');P=clf.predict_proba((Xv-mu)/sd)
from collections import defaultdict
byimg=defaultdict(list)
for i,m in enumerate(Mv): byimg[m[0]].append(i)
for thr in (0.4,0.5,0.6,0.7):
    tp=fp=fn=cls_ok=0
    for name,idx in byimg.items():
        W=None
        it_gt=[]
        idx=sorted(idx,key=lambda i:-(1-P[i][0]))
        pick=[]
        for i in idx:
            pc=1-P[i][0]
            if pc<thr: break
            x,y,r=Mv[i][1:4]
            if any(np.hypot(x-Mv[j][1],y-Mv[j][2])<max(r,Mv[j][3])*0.75 for j in pick): continue
            pick.append(i)
        ngt=Mv[idx[0]][4] if idx else 0
        pos=[i for i in pick if Yv[i]>0];
        # count unique gt matched approx: positives may duplicate same gt rarely (NMS prevents)
        tp+=len(pos);fp+=len([i for i in pick if Yv[i]==0]);fn+=max(0,ngt-len(pos))
        cls_ok+=sum(1 for i in pos if np.argmax(P[i][1:])+1==Yv[i])
    print(f'thr {thr}: precision {tp/max(1,tp+fp):.3f} recall {tp/max(1,tp+fn):.3f} class-acc {cls_ok/max(1,tp):.3f}')
