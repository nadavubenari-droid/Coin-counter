import json,numpy as np,glob,random
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
random.seed(0);np.random.seed(0)
gt=json.load(open('/home/claude/real7/gt.json'));rc=json.load(open('realcand.json'))
DEN=['0.1','0.5','1','2','5','10']
def label_cands(cands,G):
    Y=[]
    for row in cands:
        x,y,r=row[:3];lab=0;amb=False
        for g in G:
            d=np.hypot(x-g['x'],y-g['y'])
            if d<0.35*g['r'] and 0.7<r/g['r']<1.45: lab=DEN.index(g['d'])+1;break
            if d<0.7*g['r']: amb=True
        Y.append(-1 if (lab==0 and amb) else lab)
    return np.array(Y)
R={}
for p in rc:
    C=rc[p]['c'];Y=label_cands(C,gt[p]);X=np.array([c[3:] for c in C],np.float32);XY=np.array([c[:3] for c in C])
    cov=sum(1 for g in gt[p] if any(np.hypot(c[0]-g['x'],c[1]-g['y'])<0.35*g['r'] and 0.7<c[2]/g['r']<1.45 for c in C))
    R[p]=(X,Y,XY);print(p,'cands',len(C),'pos',(Y>0).sum(),'gt covered',cov,'/',len(gt[p]))
# synthetic candidates
def load_syn():
    X,Y=[],[]
    for fj in sorted(glob.glob('feat/train_*.json')):
        for it in json.load(open(fj)):
            W,H=it['w'],it['h'];G=[]
            for l in open(it['name'].replace('images','labels').replace('.jpg','.txt')):
                c,x,y,bw,bh=map(float,l.split());G.append({'x':x*W,'y':y*H,'r':(bw*W+bh*H)/4,'d':DEN[int(c)]})
            Yi=label_cands(it['c'],G);
            for row,yy in zip(it['c'],Yi): X.append(row[3:]);Y.append(yy)
    return np.array(X,np.float32),np.array(Y)
Xs,Ys=load_syn();ks=(Ys>0)|((Ys==0)&(np.random.rand(len(Ys))<0.08));Xs,Ys=Xs[ks],Ys[ks]
print('syn',len(Ys))
np.savez('cands.npz',Xs=Xs,Ys=Ys)
import pickle;pickle.dump(R,open('real.pkl','wb'))
