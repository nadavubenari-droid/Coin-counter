import cv2,glob,os,json,subprocess,sys,numpy as np
from concurrent.futures import ThreadPoolExecutor
split=sys.argv[1];files=sorted(glob.glob(f'syn/images/{split}/*.jpg'));lim=int(sys.argv[2]) if len(sys.argv)>2 else len(files)
files=files[:lim];os.makedirs('raw',exist_ok=True);os.makedirs('feat',exist_ok=True)
def batch(bi,fs):
    items=[]
    for f in fs:
        im=cv2.imread(f);h,w=im.shape[:2];k=min(1,800/max(h,w));im=cv2.resize(im,(round(w*k),round(h*k)),interpolation=cv2.INTER_AREA)
        h2,w2=im.shape[:2];p=f'raw/{os.path.basename(f)}.raw';open(p,'wb').write(cv2.cvtColor(im,cv2.COLOR_BGR2RGBA).tobytes())
        items.append({'name':f,'raw':p,'w':w2,'h':h2})
    lj=f'raw/b{split}{bi}.json';json.dump(items,open(lj,'w'))
    subprocess.run(['node','feat.js',lj,f'feat/{split}_{bi:03d}.json'],check=True)
    for it in items: os.remove(it['raw'])
B=25;bs=[files[i:i+B] for i in range(0,len(files),B)]
with ThreadPoolExecutor(2) as ex: list(ex.map(lambda a:batch(*a),enumerate(bs)))
print('done',len(files))
