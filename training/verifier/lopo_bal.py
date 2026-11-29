import json,numpy as np,pickle,sys,time
exec(open('lopo3.py').read().split("tot=dict")[0])
for d in ['real12','real14','real16','real18','real20']: gt.update(json.load(open(f'/home/claude/{d}/gt.json')))
BAL=sys.argv[1]=='1'
def bw(Y):
    c=np.bincount(Y,minlength=7).astype(float);w=np.where(c>0,len(Y)/(c*np.count_nonzero(c)+1e-9),0);return np.clip(w[Y],0.3,4)
def stage1b(ps):
    Xr=np.concatenate([R[p][0] for p in ps]);Yr=np.concatenate([R[p][1] for p in ps]);k=Yr>=0
    idx=np.random.RandomState(1).permutation(len(Ys))[:int(len(Ys)*0.3)]
    X=np.concatenate([Xs[idx]]+[Xr[k]]*4);Y=np.concatenate([Ys[idx]]+[Yr[k]]*4)
    mu=X.mean(0);sd=X.std(0)+1e-6
    if BAL:
        w=np.ones(len(Y));cm=Y>0;w[cm]=bw(Y[cm]-1)  # balance only coin types
        m=hgb().fit((X-mu)/sd,Y,sample_weight=w)
    else: m=hgb().fit((X-mu)/sd,Y)
    return m,mu,sd
groups=sorted(set(p[:2] for p in R if p[:2] in gt))
hold_list=sys.argv[2].split(',') if len(sys.argv)>2 else groups
L=N=0;conf={}
for hold in hold_list:
    tr=[p for p in R if p[:2]!=hold and p[:2] in gt]
    m1,mu,sd=stage1b(tr);S2X,S2Y=[],[]
    for p in tr:
        X,Y,XY=R[p];P=probs(m1,mu,sd,X);pk=select(P,XY);lab=match(XY,pk,gt[p[:2]])
        keep=[i for i,l in zip(pk,lab) if l>=0];labs=[l for l in lab if l>=0]
        if keep: S2X.append(stage2_feats(X,XY,P,np.array(keep)));S2Y+=labs
    S2X=np.concatenate(S2X);S2Y=np.array(S2Y)
    m2=hgb(150,7,0.1).fit(S2X,S2Y,sample_weight=bw(S2Y) if BAL else None)
    X,Y,XY=R[hold+'l'] if hold+'l' in R else R[hold];P=probs(m1,mu,sd,X);pk=np.array(select(P,XY,0.6));lab=match(XY,pk,gt[hold])
    P2=m2.predict_proba(stage2_feats(X,XY,P,pk));d2=[int(m2.classes_[np.argmax(q)]) for q in P2]
    for a,l in zip(d2,lab):
        if l>=0:
            N+=1;L+=a==l
            if a!=l: conf[(DEN[l],DEN[a])]=conf.get((DEN[l],DEN[a]),0)+1
    print(hold,L,N,flush=True)
print('BAL',BAL,'lab %.3f'%(L/N),sorted(conf.items(),key=lambda e:-e[1]))
