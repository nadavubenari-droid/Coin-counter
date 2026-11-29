import json,numpy as np,pickle,os
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
gt=json.load(open('/home/claude/real7/gt.json'));R=pickle.load(open('real.pkl','rb'));d=np.load('cands.npz');Xs,Ys=d['Xs'],d['Ys']
DEN=['0.1','0.5','1','2','5','10'];V=dict(zip(DEN,[0.1,0.5,1,2,5,10]))
def hgb(it=120,lv=15,lr=0.12): return HGB(max_iter=it,learning_rate=lr,max_leaf_nodes=lv,l2_regularization=1.0,random_state=0)
def select(P,XY,thr=0.5):
    pc=1-P[:,0];order=np.argsort(-pc);pick=[]
    for i in order:
        if pc[i]<thr: break
        x,y,r=XY[i]
        if any(np.hypot(x-XY[j][0],y-XY[j][1])<max(r,XY[j][2])*0.75 for j in pick): continue
        pick.append(i)
    return pick
REL=[3,4,5,8,10,13,15]   # zi L,a,b ; zr L,b ; zo L,b
def stage2_feats(X,XY,P,idx):
    lr=np.log(XY[idx,2]);F=X[idx]
    med=np.median(F[:,REL],0);mlr=np.median(lr)
    rel=np.column_stack([lr-mlr,F[:,REL]-med])
    return np.column_stack([P[idx,1:],rel,F[:,:24]])
def match(XY,idx,G):
    used=set();lab=[]
    for i in idx:
        x,y,r=XY[i];bi=-1;bd=1e9
        for j,g in enumerate(G):
            if j in used: continue
            dist=np.hypot(x-g['x'],y-g['y'])
            if dist<g['r']*0.6 and dist<bd: bd=dist;bi=j
        if bi>=0: used.add(bi)
        lab.append(DEN.index(G[bi]['d']) if bi>=0 else -1)
    return lab
def stage1(train_ps):
    Xr=np.concatenate([R[p][0] for p in train_ps]);Yr=np.concatenate([R[p][1] for p in train_ps]);k=Yr>=0
    idx=np.random.RandomState(1).permutation(len(Ys))[:int(len(Ys)*0.3)]
    X=np.concatenate([Xs[idx]]+[Xr[k]]*4);Y=np.concatenate([Ys[idx]]+[Yr[k]]*4)
    mu=X.mean(0);sd=X.std(0)+1e-6;m=hgb().fit((X-mu)/sd,Y);return m,mu,sd
def probs(m,mu,sd,X):
    P=m.predict_proba((X-mu)/sd);Pf=np.zeros((len(P),7));Pf[:,m.classes_]=P;return Pf
tot=dict(tp=0,fp=0,fn=0,l1=0,l2=0,n=0);ve1=[];ve2=[]
for hold in ['p1','p2','p3','p4','p5','p6','p7']:
    tr=[p for p in R if p[:2]!=hold]
    m1,mu,sd=stage1(tr)
    # stage-2 training data: for each training photo, stage-1 probs from an inner model would be ideal; use in-sample probs (optimistic) but on picked coins
    S2X,S2Y=[],[]
    for p in tr:
        X,Y,XY=R[p];P=probs(m1,mu,sd,X);pk=select(P,XY);lab=match(XY,pk,gt[p[:2]])
        keep=[i for i,l in zip(pk,lab) if l>=0];labs=[l for l in lab if l>=0]
        if keep: S2X.append(stage2_feats(X,XY,P,np.array(keep)));S2Y+=labs
    S2X=np.concatenate(S2X);S2Y=np.array(S2Y);m2=hgb(150,7,0.1).fit(S2X,S2Y)
    X,Y,XY=R[hold+'l'];P=probs(m1,mu,sd,X);pk=np.array(select(P,XY));lab=match(XY,pk,gt[hold])
    d1=[int(np.argmax(P[i,1:])) for i in pk]
    P2=m2.predict_proba(stage2_feats(X,XY,P,pk));d2=[int(m2.classes_[np.argmax(q)]) for q in P2]
    tp=sum(1 for l in lab if l>=0);l1=sum(1 for a,l in zip(d1,lab) if l>=0 and a==l);l2=sum(1 for a,l in zip(d2,lab) if l>=0 and a==l)
    gv=sum(V[g['d']] for g in gt[hold]);v1=sum(V[DEN[a]] for a in d1);v2=sum(V[DEN[a]] for a in d2)
    tot['tp']+=tp;tot['fp']+=len(pk)-tp;tot['fn']+=len(gt[hold])-tp;tot['l1']+=l1;tot['l2']+=l2;tot['n']+=len(gt[hold]);ve1.append(abs(v1-gv));ve2.append(abs(v2-gv))
    print(hold,f'{len(pk)}/{len(gt[hold])} tp {tp} | stage1 lab {l1} value {v1:.2f} | stage2 lab {l2} value {v2:.2f} | true {gv:.2f}')
print('recall %.3f prec %.3f lab1 %.3f lab2 %.3f verr1 %.2f verr2 %.2f'%(tot['tp']/tot['n'],tot['tp']/(tot['tp']+tot['fp']),tot['l1']/tot['tp'],tot['l2']/tot['tp'],np.mean(ve1),np.mean(ve2)))
