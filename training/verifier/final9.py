import json,numpy as np,pickle
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
exec(open('lopo3.py').read().split("tot=dict")[0]);gt.update(json.load(open('/home/claude/real12/gt.json')));gt.update(json.load(open('/home/claude/real14/gt.json')));gt.update(json.load(open('/home/claude/real16/gt.json')));gt.update(json.load(open('/home/claude/real18/gt.json')));gt.update(json.load(open('/home/claude/real20/gt.json')))   # reuse helpers
def bw(Y):
    c=np.bincount(Y,minlength=7).astype(float);w=np.where(c>0,len(Y)/(c*np.count_nonzero(c)+1e-9),0);return np.clip(w[Y],0.3,4)
def stage1(ps):
    Xr=np.concatenate([R[p][0] for p in ps]);Yr=np.concatenate([R[p][1] for p in ps]);k=Yr>=0
    idx=np.random.RandomState(1).permutation(len(Ys))[:int(len(Ys)*0.3)]
    X=np.concatenate([Xs[idx]]+[Xr[k]]*4);Y=np.concatenate([Ys[idx]]+[Yr[k]]*4)
    mu=X.mean(0);sd=X.std(0)+1e-6;w=np.ones(len(Y));cm=Y>0;w[cm]=bw(Y[cm]-1)
    return hgb().fit((X-mu)/sd,Y,sample_weight=w),mu,sd
ps=[p for p in R if p[:2] in gt]
m1,mu,sd=stage1(ps)
S2X,S2Y=[],[]
for p in ps:
    X,Y,XY=R[p];P=probs(m1,mu,sd,X);pk=select(P,XY);lab=match(XY,pk,gt[p[:2]])
    keep=[i for i,l in zip(pk,lab) if l>=0];labs=[l for l in lab if l>=0]
    S2X.append(stage2_feats(X,XY,P,np.array(keep)));S2Y+=labs
S2Y=np.array(S2Y);m2=hgb(150,7,0.1).fit(np.concatenate(S2X),S2Y,sample_weight=bw(S2Y))
def export(m):
    trees=[]
    for it in m._predictors:
        for t in it:
            n=t.nodes;trees.append({'f':[int(a) if not l else -1 for a,l in zip(n['feature_idx'],n['is_leaf'])],'t':[float(a) for a in n['num_threshold']],
              'l':n['left'].astype(int).tolist(),'r':n['right'].astype(int).tolist(),'v':[round(float(a),6) for a in n['value']]})
    return {'classes':[int(c) for c in m.classes_],'base':np.ravel(m._baseline_prediction).tolist(),'nc':len(m._predictors[0]),'trees':trees}
out={'mu':mu.tolist(),'sd':sd.tolist(),'s1':export(m1),'s2':export(m2),'rel':REL,'thr':0.6}
json.dump(out,open('gbt.json','w'),separators=(',',':'))
# sanity: python predict vs manual for a few rows
X,Y,XY=R['p1'];Z=(X[:5]-mu)/sd
def manual(e,z):
    raw=np.array(e['base'],float).copy();nc=e['nc']
    for k,t in enumerate(e['trees']):
        i=0
        while t['f'][i]!=-1: i=t['l'][i] if z[t['f'][i]]<=t['t'][i] else t['r'][i]
        raw[k%nc]+=t['v'][i]
    ex=np.exp(raw-raw.max());return ex/ex.sum()
print(np.round(m1.predict_proba(Z),4)[:2]);print(np.round([manual(out['s1'],z) for z in Z[:2]],4))
import os;print('size',os.path.getsize('gbt.json'))
