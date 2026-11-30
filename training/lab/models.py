import onnxruntime as ort,numpy as np,glob,os,json,collections,sys
D=sys.argv[1];names=[('cls',os.environ.get('CLS','coin_cls12.onnx')),('silver','coin_silver.onnx'),('gold','coin_gold.onnx'),('real','coin_real.onnx')]
if os.path.exists('/home/claude/onnx/coin_blur.onnx'): names.append(('blur','coin_blur.onnx'))
M={k:ort.InferenceSession(f'/home/claude/onnx/{f}') for k,f in names}
NOREF=os.environ.get('NOREF')
def sm(L):E=np.exp(L-L.max(1,keepdims=True));return E/E.sum(1,keepdims=True)
def load(f): return np.fromfile(f,np.uint8).reshape(128,128,3).astype(np.float32).transpose(2,0,1)/255
coins=sorted(set(os.path.basename(f)[:-4].rsplit('_',2)[0] for f in glob.glob(D+'/v/*.rgb')))
SC=[1,0.85,0.72,0.6];out={}
# 1) reframe: the gatekeeper on the middle framing of each scale (single view, like the app)
X=np.stack([load(f'{D}/v/{c}_{si}_1.rgb') for c in coins for si in range(4)])
pn=np.concatenate([sm(M['real'].run(None,{'x':X[i:i+64]})[0]) for i in range(0,len(X),64)])[:,1].reshape(len(coins),4)
choice={}
for i,c in enumerate(coins):
    bj=int(np.argmin(pn[i]))
    choice[c]=bj if (not NOREF and bj>0 and pn[i,bj]<pn[i,0]-0.25 and pn[i,bj]<0.5) else 0
# 2) every model on 3 framings x 4 turns at the chosen scale
for c0 in range(0,len(coins),150):
    cs=coins[c0:c0+150];X=[]
    FR=[1] if os.environ.get('VIEWS') in ('1','rot') else [0,1,2]; RO=[0] if os.environ.get('VIEWS') in ('1','frame') else [0,1,2,3]; NV=len(FR)*len(RO)
    for c in cs:
        for j in FR:
            a=load(f'{D}/v/{c}_{choice[c]}_{j}.rgb')
            for r in RO: X.append(np.rot90(a,r,(1,2)))
    X=np.ascontiguousarray(np.stack(X))
    for name,s in M.items():
        P=np.concatenate([sm(s.run(None,{'x':X[i:i+64]})[0]) for i in range(0,len(X),64)])
        for n,c in enumerate(cs): out.setdefault(c,{'k':SC[choice[c]]})[name]=P[n*NV:(n+1)*NV].mean(0).tolist()
json.dump(out,open(D+'/'+os.environ.get('AVG','avg.json'),'w'));print('coins',len(coins),'reframed',sum(1 for c in coins if choice[c]))
