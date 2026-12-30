from fold import *;import time
BI=[]
class W:
    def __init__(s):s.p=None
    def __call__(s,r):
        if s.p!=r[0]:s.n=None;s.n=Net(D+r[0]);s.p=r[0]
        return s.n.C[r[1]]
def run(IR,out,rgb,half=True,watch=None,chk=None):
    w=W();E={'rgb':torch.from_numpy(rgb.transpose(2,0,1).copy()).float()[None]};last={};peak=0;hot=[]
    use=lambda q:(q['x'] if isinstance(q['x'],list) else [q['x']])+([q['y']] if 'y' in q else [])
    for i,q in enumerate(IR):
        for k in use(q):last[k]=i
    last[out]=1e9;h=(lambda t:t.half().float()) if half else (lambda t:t)
    for i,q in enumerate(IR):
        o=q['op'];x=[E[k] for k in use(q)];X=x[0]
        if o=='conv':
            BI.append((float(X.mean((0,2,3)).abs().max()/max(1e-6,float(X.std()))),float((X.mean((0,2,3)).abs()/(X.std((0,2,3))+.05)).max()),q['out']))
            g=q['gain'].float();b=q['bias'].float();k=w(q['W']);n=k.shape[0];r=F.conv2d(X,k*g.expand(1,n,1,1).reshape(n,1,1,1) if g.dim() else k*g,h(b.reshape(-1).expand(n).contiguous()),q['strides'],0,1,q['groups'])
        elif o=='lin':
            r=0
            for a,c in zip(x,q['k']):r=h(r+h(a*h(c.float()))) if half else r+a*c.float()
            r=r+h(q['b'].float())
        elif o=='matmul':
            A=X.transpose(-1,-2) if q['tx'] else X;B=x[1].transpose(-1,-2) if q['ty'] else x[1];r=h(A*float(q['gain']))@B
        elif o=='prod':r=X*x[1]
        elif o=='pad':
            p=q['pad'];r=F.pad(X,[p[2],p[3],p[0],p[1]] if len(p)==4 else [p[6],p[7],p[4],p[5]],value=q['value'])
        elif o=='reshape':r=X.reshape(q['shape'])
        elif o=='transpose':r=X.permute(q['perm'])
        elif o=='mean':r=X.mean(q['axes'],keepdim=True)
        elif o=='rsqrt':r=(X+max(q['eps'],1e-4 if half else 0)).rsqrt()
        elif o=='silu':r=F.silu(X)
        elif o=='gelu':r=F.gelu(X,approximate='tanh')
        elif o=='clamp':r=X.clamp(q['lo'],q['hi'])
        elif o=='tanh':r=X.tanh()
        elif o=='softmax':r=X.softmax(-1)
        elif o=='concat':r=torch.cat(x,1)
        elif o=='up':r=F.interpolate(X,scale_factor=2,mode='nearest')
        elif o=='split':
            for k,v in zip(q['outs'],X.chunk(q['n'],q['axis'])):E[k]=v
            r=None
        if r is not None:
            r=h(r);E[q['out']]=r;m=float(r.abs().max())
            if not m<2000:hot.append((q['out'],o,m))
            if watch and i in watch:print(i,o,round(m,1),flush=True)
        r=None if r is None else r
        if chk and i+1 in chk:chk[i+1](E)
        X=x=r=A=B=None
        for k in use(q):
            if last[k]==i:E.pop(k,None)
    E['x']=E.get(out);return E[out][0].numpy().transpose(1,2,0),hot
if __name__=='__main__':
    from PIL import Image
    IR,out,marks=pickle.load(open('ir.pkl','rb'));half=sys.argv[1]=='16';t=time.time()
    x=np.asarray(Image.open('shots/h1_in.png'))/255.
    y,hot=run(IR,out,(x*65535).astype(int)/65535.,half);r=np.load('exact/out.npy');y=y.clip(0,1);d=np.abs(y-r)*255
    np.save(f'exact/ir{sys.argv[1]}.npy',y);print('vs exact: mean',d.mean(),'p99',np.percentile(d,99),'max',d.max(),'model change',np.abs(r-x).mean()*255,'hot',hot[:8],round(time.time()-t))
