import warnings;warnings.filterwarnings('ignore')
import coremltools as ct
from fold import *
import shutil,os,sys
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
f16=np.float16;LIMIT=88e6
IR,out,marks=pickle.load(open('ir.pkl','rb'))
use=lambda q:(q['x'] if isinstance(q['x'],list) else [q['x']])+([q['y']] if 'y' in q else [])
def shapes():
    s={'rgb':(1,3,480,640)};nets={}
    for q in IR:
        x=[torch.empty(s[k],device='meta') for k in use(q)];X=x[0];o=q['op']
        if o=='conv':
            w=wshape(q['W']);y=F.conv2d(X,torch.empty(w,device='meta'),None,q['strides'],0,1,q['groups'])
        elif o=='lin':y=sum(a*c.to('meta') if c.dim() else a for a,c in zip(x,q['k']))+(q['b'].to('meta') if q['b'].dim() else 0)
        elif o=='matmul':y=(X.mT if q['tx'] else X)@(x[1].mT if q['ty'] else x[1])
        elif o=='prod':y=X*x[1]
        elif o=='pad':p=q['pad'];y=F.pad(X,[p[2],p[3],p[0],p[1]] if len(p)==4 else [p[6],p[7],p[4],p[5]])
        elif o=='reshape':y=X.reshape(q['shape'])
        elif o=='transpose':y=X.permute(q['perm'])
        elif o=='mean':y=X.mean(q['axes'],keepdim=True)
        elif o=='concat':y=torch.cat(x,1)
        elif o=='up':y=F.interpolate(X,scale_factor=2)
        elif o=='split':
            for k,v in zip(q['outs'],X.chunk(q['n'],q['axis'])):s[k]=tuple(v.shape)
            continue
        else:y=X
        s[q['out']]=tuple(y.shape)
    return s
_n={}
def net(p):
    if p not in _n:
        if len(_n)>1:_n.clear()
        _n[p]=Net(D+p)
    return _n[p]
def wshape(r):return tuple(net(r[0]).C[r[1]].shape)
def chunks():
    size={};seen=set()
    a=0;out_=[];start=0;acc=0
    for name,end in marks:
        sz=sum(int(np.prod(wshape(q['W']))) for q in IR[a:end] if q['op']=='conv')
        if acc and acc+sz>LIMIT:out_.append((start,a));start=a;acc=0
        acc+=sz;a=end;print(name,round(sz/1e6,1),end=' ')
    out_.append((start,len(IR)));print();return out_
def emit(i,a,b,ins,outs,sh):
    from coremltools.converters.mil.mil import Program,Function
    P_=Program();f=Function({k:mb.placeholder(shape=sh[k],dtype=types.fp16) for k in ins},opset_version=ct.target.iOS16)
    with f:
        E={k:f.inputs[k] for k in ins};c=lambda v:f16(v.numpy()) if v.dim() else f16(float(v))
        for q in IR[a:b]:
            o=q['op'];x=[E[k] for k in use(q)];X=x[0]
            if o=='conv':
                n=net(q['W'][0]);w=q['W'][1];N=wshape(q['W'])[0];g=q['gain'].double().reshape(-1).expand(N);bias=f16(q['bias'].reshape(-1).expand(N).numpy())
                if w in n.Q:
                    d,s,z,ax=n.Q[w];d=d.numpy();s=torch.as_tensor(s).double().reshape(-1);assert int(ax)==0
                    s=s.expand(N)*g;sg=torch.sign(s);z=torch.as_tensor(z).reshape(-1).expand(N)
                    assert d.dtype==np.int8 and (s>0).all(),(d.dtype,s.min());sf=f16(s.numpy());assert (sf>0).all()
                    W=mb.constexpr_affine_dequantize(quantized_data=d,zero_point=z.numpy().astype(np.int8),scale=sf,axis=0)
                else:W=f16((n.C[w].double()*g.reshape(-1,*[1]*(n.C[w].dim()-1))).numpy());FL.append(W.size)
                r=mb.conv(x=X,weight=W,bias=bias,strides=q['strides'],pad_type='valid',groups=q['groups'])
            elif o=='lin':
                r=None
                for u,k in zip(x,q['k']):
                    t=u if k.dim()==0 and k==1 else mb.mul(x=u,y=c(k));r=t if r is None else mb.add(x=r,y=t)
                if q['b'].dim() or q['b']!=0:r=mb.add(x=r,y=c(q['b']))
            elif o=='matmul':r=mb.matmul(x=mb.mul(x=X,y=f16(float(q['gain']))),y=x[1],transpose_x=q['tx'],transpose_y=q['ty'])
            elif o=='prod':r=mb.mul(x=X,y=x[1])
            elif o=='pad':
                p=q['pad'];p=[0]*(8-len(p))+list(p);r=mb.pad(x=X,pad=p,mode='constant',constant_val=f16(q['value']))
            elif o=='reshape':r=mb.reshape(x=X,shape=[int(v) for v in sh[q['out']]])
            elif o=='transpose':r=mb.transpose(x=X,perm=q['perm'])
            elif o=='mean':
                # Two short steps: a long FP16 sum stops growing.
                u=sh[q['x']];ax,=q['axes'];n=u[ax];p=max(d for d in range(1,int(n**.5)+1) if n%d==0)
                if len(u)==3 and ax==2:r=mb.reduce_mean(x=mb.reduce_mean(x=mb.reshape(x=X,shape=[u[0],u[1],p,n//p]),axes=[3],keep_dims=True),axes=[2],keep_dims=False)
                elif len(u)==4 and ax==1:r=mb.reshape(x=mb.reduce_mean(x=mb.reduce_mean(x=mb.reshape(x=X,shape=[1,p,n//p,u[2]*u[3]]),axes=[2],keep_dims=True),axes=[1],keep_dims=True),shape=[1,1,u[2],u[3]])
                else:raise Exception((u,ax))
            elif o=='rsqrt':r=mb.rsqrt(x=X,epsilon=f16(max(q['eps'],1e-4)))
            elif o=='silu':r=mb.silu(x=X)
            elif o=='gelu':r=mb.gelu(x=X,mode='TANH_APPROXIMATION')
            elif o=='tanh':r=mb.tanh(x=X)
            elif o=='clamp':r=mb.clip(x=X,alpha=f16(max(-60000,q['lo'])),beta=f16(min(60000,q['hi'])))
            elif o=='softmax':r=mb.softmax(x=X,axis=-1)
            elif o=='concat':r=mb.concat(values=x,axis=1)
            elif o=='up':r=mb.upsample_nearest_neighbor(x=X,scale_factor_height=2,scale_factor_width=2)
            elif o=='split':
                for k,v in zip(q['outs'],mb.split(x=X,num_splits=q['n'],axis=q['axis'])):E[k]=v
                continue
            E[q['out']]=r
        f.set_outputs([mb.identity(x=E[k],name='o_'+k) for k in outs])
    P_.add_function('main',f)
    pp=ct.PassPipeline.DEFAULT;pp.remove_passes({'common::fuse_elementwise_to_batchnorm'})
    m=ct.convert(P_,pass_pipeline=pp,convert_to='mlprogram',minimum_deployment_target=ct.target.iOS16,compute_precision=ct.precision.FLOAT16,inputs=[ct.TensorType(name=k,shape=sh[k],dtype=f16) for k in ins],outputs=[ct.TensorType(name='o_'+k,dtype=f16) for k in outs],skip_model_load=True)
    p=f'{OUT}/Detail{i}.mlpackage';shutil.rmtree(p,ignore_errors=True);m.save(p)
FL=[];OUT=os.environ.get('OUT','sdout')
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True);sh=shapes();C=chunks();last={}
    for i,q in enumerate(IR):
        for k in use(q):last[k]=i
    last[out]=1e9;made={'rgb':-1}
    for i,q in enumerate(IR):
        for k in q.get('outs',[q.get('out')]):made[k]=i
    man=[]
    for i,(a,b) in enumerate(C):
        ins=[k for k in made if made[k]<a and any(k in use(q) for q in IR[a:b])];outs=[k for k in made if a<=made[k]<b and last.get(k,-1)>=b]
        man.append(dict(ins=ins,outs=outs))
    print(man);json.dump(dict(chunks=man,out=out),open(OUT+'/plan.json','w'))
    for i in ([int(v) for v in sys.argv[1:]] or range(len(C))):emit(i,*C[i],man[i]['ins'],man[i]['outs'],sh);print('saved',i,flush=True)
    print('float weights',sum(FL))
