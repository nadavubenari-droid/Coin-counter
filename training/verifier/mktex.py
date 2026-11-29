import cv2,numpy as np,random,string
rng=np.random.default_rng(0);random.seed(0)
W,H=1024,768
def noise(scale,oct=4):
    img=np.zeros((H,W),np.float32)
    for o in range(oct):
        s=max(2,int(scale/(2**o)));n=rng.random((H//s+2,W//s+2)).astype(np.float32)
        img+=cv2.resize(n,(W,H),interpolation=cv2.INTER_CUBIC)/(2**o)
    return (img-img.min())/(img.max()-img.min()+1e-6)
def col(): return np.array([random.randint(0,255) for _ in range(3)],np.float32)
def colorize(g,c1,c2): return g[:,:,None]*c1+(1-g[:,:,None])*c2
def wood():
    y,x=np.mgrid[0:H,0:W].astype(np.float32);n=noise(200)*random.uniform(5,20)
    g=(np.sin((x*np.cos(a:=random.uniform(0,3.14))+y*np.sin(a))/random.uniform(4,15)+n)+1)/2
    base=np.array([random.randint(20,90),random.randint(60,140),random.randint(110,200)],np.float32)
    return colorize(g*0.4+noise(40)*0.6,base,base*0.6)
def marble():
    n=noise(300,6);v=np.abs(np.sin(n*random.uniform(10,30)));g=1-v**0.2*random.uniform(0.2,0.6)
    g=g*(0.85+0.15*noise(8,2));c=random.uniform(170,240)
    out=np.dstack([g*c]*3);out+= (rng.random((H,W,1))<0.01)*(-random.uniform(50,120))
    return cv2.GaussianBlur(out,(0,0),1)
def fabric():
    y,x=np.mgrid[0:H,0:W].astype(np.float32);p=random.uniform(3,9)
    g=0.5+0.25*np.sin(x/p)+0.25*np.sin(y/p);g=g*0.6+noise(60)*0.4
    return colorize(g,col(),col()*0.7)
def grid():
    c1,c2=col(),col();img=(np.ones((H,W,3),np.float32)*c1).astype(np.uint8);s=random.randint(20,80)
    for i in range(0,W,s): cv2.line(img,(i,0),(i,H),c2.tolist(),random.randint(1,3))
    for j in range(0,H,s): cv2.line(img,(0,j),(W,j),c2.tolist(),random.randint(1,3))
    return img.astype(np.float32)
def banknote():
    c1=col();c2=col();img=colorize(noise(random.uniform(100,400)),c1,c2)
    y,x=np.mgrid[0:H,0:W].astype(np.float32)
    for _ in range(random.randint(1,4)):  # guilloche
        cx,cy=random.uniform(0,W),random.uniform(0,H);r=np.hypot(x-cx,y-cy);a=np.arctan2(y-cy,x-cx)
        g=(np.sin(r/random.uniform(2,6)+np.sin(a*random.randint(6,20))*random.uniform(2,8))>0.6).astype(np.float32)
        img=img*(1-0.3*g[:,:,None])+0.3*g[:,:,None]*col()
    img=np.clip(img,0,255).astype(np.uint8)
    for _ in range(random.randint(5,30)):  # text, numbers, big round digits (hard negatives)
        t=''.join(random.choice(string.ascii_letters+string.digits+'0000') for _ in range(random.randint(1,8)))
        cv2.putText(img,t,(random.randint(-50,W),random.randint(0,H)),random.choice([0,2,3,4,6]),random.uniform(0.5,6),col().tolist(),random.randint(1,12))
    for _ in range(random.randint(0,6)):  # circles / ellipses / rings that are NOT coins
        cv2.ellipse(img,(random.randint(0,W),random.randint(0,H)),(random.randint(10,120),random.randint(10,120)),random.uniform(0,180),0,360,col().tolist(),random.choice([-1,2,4,8]))
    return img.astype(np.float32)
def solid():
    return np.ones((H,W,3),np.float32)*col()+noise(50)[:,:,None]*random.uniform(0,40)
def paper_clutter():
    img=np.clip(solid(),0,255).astype(np.uint8)
    for _ in range(random.randint(3,15)):
        pts=np.array([[random.randint(0,W),random.randint(0,H)] for _ in range(4)],np.int32);cv2.fillPoly(img,[pts],col().tolist())
    return cv2.GaussianBlur(img,(0,0),random.uniform(0.1,2)).astype(np.float32)
gens=[wood,marble,fabric,grid,banknote,banknote,solid,paper_clutter]
for i in range(400):
    g=random.choice(gens);img=g();
    if random.random()<0.5: img=img*(0.7+0.6*noise(500,2)[:,:,None])
    cv2.imwrite(f'tex/{i:03d}_{g.__name__}.jpg',np.clip(img,0,255).astype(np.uint8))
print('ok')
