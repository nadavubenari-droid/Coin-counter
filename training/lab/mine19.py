# hard "not a coin" examples from the training video frames: circles the finder sees far from every real coin of the layout
import os,glob,json,numpy as np
exec(open('/home/claude/lab/video2_19.py').read().split("out=sys.argv[2]")[0])
OUT='/home/claude/coin-counter/training/crops/x'; n=0
REF0=REF
V=[('/tmp/vid5/f3',None,99),('/tmp/vid6/f3','/tmp/ref3.json',99),('/tmp/vid7/f3','/tmp/ref4.json',99),('/tmp/vid8/f3','/tmp/ref4.json',26),('/tmp/vid9/f3','/tmp/ref5.json',99),('/tmp/vid10/f3','/tmp/ref5.json',26),
   ('/tmp/v58655/f3','/tmp/ref_wood.json',99),('/tmp/v58657/f3','/tmp/ref_wood.json',30),('/tmp/v58663/f3','/tmp/ref_blue.json',99),('/tmp/v58664/f3','/tmp/ref_blue.json',30)]
for vi,(vd,ref,hold) in enumerate(V):
    REF=REF0 if ref is None else [(d,tuple(p)) for d,p in json.load(open(ref))]
    RL=[d for d,_ in REF]; RP=np.array([p for _,p in REF],float); N=len(RP); k=0
    for f in sorted(glob.glob(vd+'/*.png'))[::3]:
        fr=int(os.path.basename(f)[2:5])
        if fr>=hold: continue
        im=Image.open(f).convert('RGB'); C=tiled(im)
        if len(C)<20: continue
        P=np.array([[c['x'],c['y']] for c in C]); rmed=np.median([c['r'] for c in C]); b=align(P,rmed)
        if b is None or len(b[1])<N*.85: continue
        Q=b[3]
        for j,c in enumerate(C):
            if np.min(np.hypot(Q[:,0]-c['x'],Q[:,1]-c['y']))>1.6*rmed and 0.6<c['r']/rmed<1.6:
                crop(im,c).save(f'{OUT}/hn19_{vi}_{fr:03d}_{j}_1.jpg',quality=92); n+=1; k+=1
    print(vd,k,flush=True)
print('hard non-coins',n)
