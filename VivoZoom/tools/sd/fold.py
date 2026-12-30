# Fold the integer-emulation SD graph into an ordinary float graph.
# A tensor is a Lin: sum(coef*base)+bias. floor(x)=x-0.5 on average, round/clip = identity.
from mil import *;import pickle
D=S+'/vivo/SDTests/';P='highratio'
ts=lambda v:torch.as_tensor(v,dtype=torch.float64)
class L:
    def __init__(s,t,b):s.t={k:ts(v) for k,v in t.items()};s.b=ts(b)
IR=[];cnt=[0];virt={}   # virt: conv/matmul nodes whose output scale is still free
def new(op,**k):
    cnt[0]+=1;n=f't{cnt[0]}';IR.append(dict(op=op,out=n,**k));return n
def sc(v):
    v=ts(v)
    if v.numel()==1:return v.reshape(())
    if (v-v.flatten()[0]).abs().max()<=1e-7*v.abs().max():return v.flatten()[0]
    return v
def mat(x,c,s):  # -> base name of (x-c)/s
    b=sc((x.b-c)/s);T={k:sc(v/s) for k,v in x.t.items()};parts=[]
    for k,v in T.items():
        if k in virt:
            q=virt[k]
            if q['op']=='conv':
                one=len(T)==1;parts.append((new('conv',x=q['x'],W=q['W'],gain=v,bias=b if one else ts(0),strides=q['strides'],groups=q['groups']),ts(1)));b=ts(0) if one else b
            else: assert v.dim()==0;parts.append((new('matmul',x=q['x'],y=q['y'],tx=q['tx'],ty=q['ty'],gain=v),ts(1)))
        else:parts.append((k,v))
    if len(parts)==1 and parts[0][1].dim()==0 and parts[0][1]==1 and b.dim()==0 and b.abs()<1e-7:return parts[0][0]
    return new('lin',x=[p[0] for p in parts],k=[p[1] for p in parts],b=b)
def centred(x):  # like real, but any bias stays outside: a large one would drown the signal in an FP16 convolution
    (k,a),=x.t.items();a=sc(a)
    if k in virt or a.dim():
        s=a.abs().max();return mat(x,x.b,s),s,sc(x.b)
    return k,a,sc(x.b)
def real(x):  # single real base with scalar coef -> (name,coef,bias)
    (k,a),=x.t.items();a=sc(a);b=sc(x.b)
    if k in virt or a.dim() or b.dim():
        s=a.abs().max();k=mat(x,0,s);return k,s,ts(0)
    return k,a,b
def fold(net,x0,st):
    E={'codes':x0};zp={};zero=lambda v:float(ts(v).flatten()[0])
    # zero points: code tensors consumed as (code-zp)
    for t,n,a in net.O:
        if t=='add' and a['x'][0].__class__ is str and isinstance(a['y'][0],str) and a['y'][0] in net.C:
            v=net.C[a['y'][0]]
            if not torch.is_tensor(v) or v.numel()==1:zp.setdefault(a['x'][0],-float(v))
        if t=='pad':zp.setdefault(a['x'][0],float(net.C[a['constant_val'][0]] if isinstance(a['constant_val'][0],str) else a['constant_val'][0][1]))
    for i,(t,n,a) in enumerate(net.O):
        def G(k,d=None):
            if k not in a:return d
            y=a[k][0];return y[1] if isinstance(y,tuple) else E[y] if y in E else net.C[y]
        o=n[0];x=G('x') if 'x' in a else None
        if x is not None and not isinstance(x,L) and t not in('mul','add','sub','gather'):x=L({},x)
        if t in('mul','add','sub'):
            y=G('y');c=lambda v:v.b if isinstance(v,L) and not v.t else v
            x,y=c(x),c(y)
            if not isinstance(x,L) and not isinstance(y,L):
                E[o]=L({},ts(x)*ts(y) if t=='mul' else ts(x)+ts(y) if t=='add' else ts(x)-ts(y));continue
            if t=='mul':
                if not isinstance(x,L):x,y=y,x
                if isinstance(y,L):
                    same=x is y;p=max(v.abs().max() for v in x.t.values());u=mat(x,0,p);q,w=(p,u) if same else (lambda q:(q,mat(y,0,q)))(max(v.abs().max() for v in y.t.values()))
                    r=L({new('prod',x=u,y=w):p*q},0)
                else:y=ts(y);r=L({k:v*y for k,v in x.t.items()},x.b*y)
            else:
                q=1 if t=='add' else -1
                if not isinstance(x,L):r=L({k:v*q for k,v in y.t.items()},ts(x)+q*y.b)
                elif not isinstance(y,L):r=L(x.t,x.b+q*ts(y))
                else:
                    d=dict(x.t)
                    for k,v in y.t.items():d[k]=d.get(k,ts(0))+q*v
                    m=max([v.abs().max() for v in list(x.t.values())+list(y.t.values())]+[ts(0)])
                    r=L({k:v for k,v in d.items() if v.abs().max()>1e-9*m},x.b+q*y.b)
        elif t=='floor':r=L(x.t,x.b-.5)
        elif t in('round','identity'):r=x
        elif t=='clip':
            if not x.t:r=x
            elif len(x.t)==1 and list(x.t)[0] not in virt and sc(list(x.t.values())[0]).dim()==0 and sc(x.b).dim()==0:r=x
            else:
                mean,std,lo,hi=st[o];c=zp.get(o,mean);s=max(1e-6,((mean-c)**2+std**2)**.5,max(abs(hi-c),abs(lo-c))/40);
                u=mat(x,c,s);al,be=float(G('alpha')),float(G('beta'))
                if lo<=al or hi>=be or 'coder' in net.p:u=new('clamp',x=u,lo=(al-c)/s if lo<=al or 'coder' in net.p else -1e4,hi=(be-c)/s if hi>=be or 'coder' in net.p else 1e4)
                r=L({u:s},c)
        elif t=='conv':
            assert G('pad_type')=='valid' and G('dilations')==[1,1];W=G('weight').double();g=int(G('groups',1));B=G('bias');sw=W.sum((2,3))
            xb=x.b
            def ap(b):
                b=sc(b)
                if b.dim()==0:r=sw.sum(1)*b
                else:
                    b=b.reshape(1,-1).expand(1,W.shape[1]*g)
                    r=(sw*b).sum(1) if g==1 else (sw*b.reshape(g,-1).repeat_interleave(W.shape[0]//g,0)).sum(1)
                return r.reshape(1,-1,1,1)
            b=ap(xb)+(0 if B is None else B.double().reshape(1,-1,1,1))
            if not x.t:r=L({},b)
            else:
                k,s,bb=centred(x)
                if list(x.t)[0]!=k:b=ap(bb)+(0 if B is None else B.double().reshape(1,-1,1,1))
                wn=a['weight'][0];q=dict(op='conv',x=k,W=(net.p,wn),strides=G('strides'),groups=g);v=f'v{len(virt)}';virt[v]=q;r=L({v:s},b)
        elif t=='pad':
            assert G('mode')=='constant';k,s,b=real(x);r=L({new('pad',x=k,pad=G('pad'),value=float((float(G('constant_val'))-b)/s)):s},b)
        elif t=='reshape':k,s,b=real(x);r=L({new('reshape',x=k,shape=G('shape')):s},b)
        elif t=='transpose':k,s,b=real(x);r=L({new('transpose',x=k,perm=G('perm')):s},b)
        elif t=='reduce_mean':k,s,b=real(x);r=L({new('mean',x=k,axes=G('axes')):s},b)
        elif t=='rsqrt':
            (k,s),=x.t.items();s=sc(s);assert s.dim()==0 and sc(x.b).abs()<1e-9 and k not in virt;r=L({new('rsqrt',x=k,eps=float(G('epsilon',0)/s)):s**-.5},0)
        elif t in('silu','gelu'):r=L({new(t,x=mat(x,0,1)):1.},0)
        elif t=='softmax':r=L({new('softmax',x=mat(L(x.t,0),0,1)):1.},0)
        elif t=='matmul':
            y=G('y');p=max(v.abs().max() for v in x.t.values());q=max(v.abs().max() for v in y.t.values())
            v=f'v{len(virt)}';virt[v]=dict(op='matmul',x=mat(x,0,p),y=mat(y,0,q),tx=bool(G('transpose_x')),ty=bool(G('transpose_y')));r=L({v:p*q},0)
        elif t=='concat':
            xs=[real(E[y]) for y in a['values']];C=[SH[k[0]] if 0 else None for k in xs]
            r=('cat',xs,G('axis'))
            cs=[width(net,y) for y in a['values']];co=torch.cat([s.expand(c) for (k,s,b),c in zip(xs,cs)]).reshape(1,-1,1,1);bi=torch.cat([b.expand(c) for (k,s,b),c in zip(xs,cs)]).reshape(1,-1,1,1)
            r=L({new('concat',x=[k for k,_,_ in xs]):co},bi)
        elif t=='split':
            k,s,b=real(x);cnt[0]+=1;ns=[f't{cnt[0]}_{j}' for j in range(len(n))];IR.append(dict(op='split',outs=ns,x=k,axis=G('axis'),n=len(n)))
            for m,z in zip(n,ns):E[m]=L({z:s},b)
            continue
        elif t=='upsample_nearest_neighbor':k,s,b=real(x);r=L({new('up',x=k):s},b)
        elif t=='cast':r=x
        elif t=='gather':
            x=G('indices')
            if o=='gather_0':r=x
            else:k=mat(x,30509,3/0.00012982514454051852);r=L({new('tanh',x=k):36924.65506767},32009.)
        else:raise Exception(t)
        E[o]=r
    return E[net.out[0]]
WD={}
def width(net,y):return WD[(net.p,y)]
def load(p):
    n=Net(p);n.p=p[len(D):];return n
def widths(net,shape):
    # channel counts of concat inputs: from the last conv/clip chain, via a zero-size dry run on meta tensors
    x=torch.empty(shape,device='meta');rec={}
    C=net.C;net.C={k:(v.to('meta') if torch.is_tensor(v) and v.numel()>1 else v) for k,v in C.items()}
    def hk(i,t,n,a,E):
        if t=='concat':
            for y in a['values']:WD[(net.p,y)]=E[y].shape[1]
    net(x,hk);net.C=C
def build(st):
    plan=json.load(open(D+f'Programs/{P}/plan.json'));saved={p['concat'] for p in plan if p['concat'] is not None}
    n=load(D+P+'_encoder.mlpackage');enc=x=fold(n,L({'rgb':65535.},0),st[P+'_encoder']);live={};marks=[(P+'_encoder',len(IR))]
    for p in plan:
        if p['concat'] is not None:
            (k,sq),kc=live.pop(p['concat']);i=p['input_q'];q=sq
            A=real(x);y=L({a:v*q[1]/i[1] for a,v in k.t.items()},(k.b-q[0])*q[1]/i[1]+i[0]);B=real(y);ca=p['shape'][1]-kc
            f=lambda j:torch.cat([A[j].expand(ca),B[j].expand(kc)]).reshape(1,-1,1,1)
            x=L({new('concat',x=[A[0],B[0]]):f(1)},f(2))
        n=load(D+f"Programs/{P}/SD{p['k']}.mlpackage")
        if any(o[0]=='concat' for o in n.O):widths(n,p['shape'])
        x=fold(n,x,st[f"SD{p['k']}"])
        if p['k'] in saved:live[p['k']]=((x,p['output_q']),p['out'][1])
        marks.append((f"SD{p['k']}",len(IR)))
        x_=x
    a=(32352,0.00012155278091086075,34807,0.00014950873446650803,30509,0.00012982514454051852);al=.7537
    comb=lambda u,v:L({**{k:c*a[1]/al**.5/a[5] for k,c in u.t.items()},**{k:-c*(1-al)**.5*a[3]/al**.5/a[5] for k,c in v.t.items()}},((u.b-a[0])*a[1]-(1-al)**.5*(v.b-a[2])*a[3])/al**.5/a[5]+a[4])
    y=comb(enc,x);n=load(D+P+'_decoder.mlpackage');y=fold(n,y,st[P+'_decoder'])
    out=mat(y,7980,1/1.9475597582641058e-05);marks.append((P+'_decoder',len(IR)));return out,marks
if __name__=='__main__':
    import time;t=time.time();st=pickle.load(open('stats.pkl','rb'));out,marks=build(st)
    pickle.dump((IR,out,marks),open('ir.pkl','wb'));from collections import Counter
    print(len(IR),Counter(q['op'] for q in IR),out,round(time.time()-t))
    big=[(q['out'],max(float(ts(k).abs().max()) for k in q['k'])) for q in IR if q['op']=='lin' and max(float(ts(k).abs().max()) for k in q['k'])>1000];print('big',big[:9])
