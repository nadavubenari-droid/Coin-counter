# the real labelled photos in stress-lab format (so every change is checked on real photos too)
import json,os,glob
D='/tmp/labR';os.makedirs(D+'/v',exist_ok=True);man=[];i=0
for d in ['real7','real12','real14','real16','real18','real20']:
    gt=json.load(open(f'/home/claude/{d}/gt.json'))
    for p,G in gt.items():
        W,H=map(int,open(f'/tmp/hr_{d}_{p}.dim').read().split());k=W/int(open(f'/home/claude/{d}/{p}.jpg.dim').read().split()[0])
        for e in ('raw','dim'):
            if not os.path.exists(f'{D}/s{i}.{e}'): os.symlink(f'/tmp/hr_{d}_{p}.{e}',f'{D}/s{i}.{e}')
        man.append({'id':i,'GT':[{'x':g['x']*k,'y':g['y']*k,'r':g['r']*k,'d':g['d']} for g in G],'cond':{'bg':'real','light':'real','dist':'real','blur':'real','tilt':'real'}});i+=1
for t,n in [('t7',5),('t8',7)]:
    meta=json.load(open(f'/tmp/{t}/meta.json'));lab=json.load(open(f'/tmp/{t}/labels.json'))
    for j in range(n):
        W,H=map(int,open(f'/tmp/{t}/h{j}.dim').read().split());k=max(W,H)/800
        for e in ('raw','dim'):
            if not os.path.exists(f'{D}/s{i}.{e}'): os.symlink(f'/tmp/{t}/h{j}.{e}',f'{D}/s{i}.{e}')
        man.append({'id':i,'GT':[{'x':meta[str(j)][int(q)]['x']*k,'y':meta[str(j)][int(q)]['y']*k,'r':meta[str(j)][int(q)]['r']*k,'d':dd} for q,dd in lab[str(j)].items()],'cond':{'bg':'real','light':'real','dist':'real','blur':'real','tilt':'real'}});i+=1
json.dump(man,open(D+'/manifest.json','w'));print(len(man),'photos',sum(len(m['GT']) for m in man),'coins')
