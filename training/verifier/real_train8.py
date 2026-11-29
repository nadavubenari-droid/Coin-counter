import json,numpy as np,glob,random
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
random.seed(0);np.random.seed(0)
gt=json.load(open('/home/claude/real7/gt.json'));rc=json.load(open('realcand.json'));rc.update({k:v for k,v in json.load(open('realcand_l.json')).items()});rc.update({k:v for k,v in json.load(open('realcand_c.json')).items()});rc.update(json.load(open('realcand_o.json')));rc.update(json.load(open('realcand_n.json')));rc.update(json.load(open('realcand_f.json')));rc.update(json.load(open('realcand_g.json')));rc.update(json.load(open('realcand_h.json')));gt.update(json.load(open('/home/claude/real12/gt.json')));gt.update(json.load(open('/home/claude/real14/gt.json')));gt.update(json.load(open('/home/claude/real16/gt.json')));gt.update(json.load(open('/home/claude/real18/gt.json')));gt.update(json.load(open('/home/claude/real20/gt.json')))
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
    C=rc[p]['c'];G=gt[p[:2]];Y=label_cands(C,G);X=np.array([c[3:] for c in C],np.float32);XY=np.array([c[:3] for c in C])
    cov=sum(1 for g in G if any(np.hypot(c[0]-g['x'],c[1]-g['y'])<0.35*g['r'] and 0.7<c[2]/g['r']<1.45 for c in C))
    R[p]=(X,Y,XY);print(p,'cands',len(C),'pos',(Y>0).sum(),'gt covered',cov,'/',len(G))
import pickle;pickle.dump(R,open('real.pkl','wb'))
