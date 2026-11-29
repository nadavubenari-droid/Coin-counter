import json,numpy as np,pickle,sys
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
gt=json.load(open('/home/claude/real7/gt.json'));R=pickle.load(open('real.pkl','rb'));d=np.load('cands.npz');Xs,Ys=d['Xs'],d['Ys']
DEN=['0.1','0.5','1','2','5','10'];V=dict(zip(DEN,[0.1,0.5,1,2,5,10]))
mode=sys.argv[1] if len(sys.argv)>1 else 'hgb'; useSyn=float(sys.argv[2]) if len(sys.argv)>2 else 1.0; rep=int(sys.argv[3]) if len(sys.argv)>3 else 10
def fit(X,Y):
    if mode=='hgb': import os; m=HistGradientBoostingClassifier(max_iter=int(os.environ.get('IT',300)),learning_rate=float(os.environ.get('LR',0.08)),max_leaf_nodes=int(os.environ.get('LV',31)),l2_regularization=1.0,random_state=0)
    else: m=MLPClassifier(hidden_layer_sizes=(64,32),alpha=1e-3,max_iter=300,early_stopping=True,random_state=0)
    mu=X.mean(0);sd=X.std(0)+1e-6;m.fit((X-mu)/sd,Y);return m,mu,sd
def select(P,XY,thr=0.5):
    pc=1-P[:,0];order=np.argsort(-pc);pick=[]
    for i in order:
        if pc[i]<thr: break
        x,y,r=XY[i]
        if any(np.hypot(x-XY[j][0],y-XY[j][1])<max(r,XY[j][2])*0.75 for j in pick): continue
        pick.append(i)
    return pick
tot=dict(tp=0,fp=0,fn=0,lab=0,n=0);verr=[]
for hold in R:
    Xr=np.concatenate([R[p][0] for p in R if p!=hold]);Yr=np.concatenate([R[p][1] for p in R if p!=hold])
    k=Yr>=0;Xr,Yr=Xr[k],Yr[k]
    ns=int(len(Ys)*useSyn);idx=np.random.RandomState(1).permutation(len(Ys))[:ns]
    X=np.concatenate([Xs[idx]]+[Xr]*rep);Y=np.concatenate([Ys[idx]]+[Yr]*rep)
    m,mu,sd=fit(X,Y)
    Xh,Yh,XYh=R[hold];P=m.predict_proba((Xh-mu)/sd)
    # ensure columns map to classes 0..6
    Pf=np.zeros((len(P),7));Pf[:,m.classes_]=P
    pick=select(Pf,XYh)
    G=gt[hold];used=set();tp=lab=0;val=0
    for i in pick:
        dd=DEN[int(np.argmax(Pf[i,1:]))];val+=V[dd]
        x,y,r=XYh[i];bi=-1;bd=1e9
        for j,g in enumerate(G):
            if j in used: continue
            dist=np.hypot(x-g['x'],y-g['y'])
            if dist<g['r']*0.6 and dist<bd: bd=dist;bi=j
        if bi>=0: used.add(bi);tp+=1;lab+=dd==G[bi]['d']
    fp=len(pick)-tp;fn=len(G)-tp;gv=sum(V[g['d']] for g in G)
    tot['tp']+=tp;tot['fp']+=fp;tot['fn']+=fn;tot['lab']+=lab;tot['n']+=len(G);verr.append(abs(val-gv))
    print(hold,f'found {len(pick)}/{len(G)} tp {tp} fp {fp} fn {fn} lab {lab}/{tp} value {val:.2f} vs {gv:.2f}')
print(mode,useSyn,rep,'recall %.3f precision %.3f labelacc %.3f mean|value err| %.2f'%(tot['tp']/tot['n'],tot['tp']/(tot['tp']+tot['fp']),tot['lab']/max(1,tot['tp']),np.mean(verr)))
