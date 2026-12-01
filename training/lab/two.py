import os,glob,numpy as np,sys
exec(open('/home/claude/lab/video19.py').read().split("out=sys.argv")[0])
M={k:ort.InferenceSession(f'/home/claude/onnx/coin_all{k}.onnx') for k in sys.argv[1].split(',')}
OUTD='/tmp/t2crops'; os.makedirs(OUTD,exist_ok=True)
stats={k:dict(fr=0,found=0,right=0,fake=0,said={}) for k in M}
for v in range(12,18):
    fs=sorted(glob.glob(f'/tmp/t2_{v}/f3/*.png')); n=len(fs); cut=int(n*0.7)
    for j,f in enumerate(fs):
        im=Image.open(f).convert('RGB'); W,H=im.size
        k0=800/max(W,H); tw,th=round(W*k0),round(H*k0)
        C=tiled(im)
        low=[dict(c,x=c['x']/k0,y=c['y']/k0,r=c['r']/k0) for c in det(np.asarray(im.resize((tw,th),Image.BOX)),thr=0.05)]
        cand=sorted(C+low,key=lambda c:-c['conf'])
        if not cand: continue
        coin=cand[0]                     # the one coin in the picture: the strongest circle
        fr=int(os.path.basename(f)[2:5]); hold=j>=cut
        if coin['conf']>=0.15:
            for q,sc in enumerate([0.95,1,1.05]): crop(im,coin,sc).save(f'{OUTD}/vid{v}_{fr:03d}_0_{q}.jpg',quality=92)
        if not hold and '--all' not in sys.argv: continue
        X=np.stack([np.asarray(crop(im,c),np.float32).transpose(2,0,1)/255 for c in C]) if C else None
        for k,m in M.items():
            st=stats[k]; st['fr']+=1
            if X is None: continue
            g=lambda mm:sum(sm(mm.run(None,{'x':np.ascontiguousarray(np.rot90(X,r,(2,3)))})[0]) for r in range(4))/4
            G=g(GK)[:,1]; P=g(m)
            for i,c in enumerate(C):
                if G[i]>=0.95 or P[i,6]>=0.9: continue
                if np.hypot(c['x']-coin['x'],c['y']-coin['y'])<coin['r']*0.6 and coin['conf']>=0.15:
                    st['found']+=1; d=CL[int(P[i,:6].argmax())]; st['right']+=d=='2'; st['said'][d]=st['said'].get(d,0)+1
                else: st['fake']+=1
for k,s in stats.items(): print(f"type model {k}: frames {s['fr']}  2 ₪ found {s['found']}  called 2 ₪ {s['right']} ({100*s['right']/max(1,s['found']):.0f}%)  said {s['said']}  other circles counted {s['fake']}")
