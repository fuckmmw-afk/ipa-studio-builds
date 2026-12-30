# Collapse the integer emulation graph (VivoGAN) into an ordinary float UNet.
# Every tensor is tracked as sum(scale_c * base) + bias_c. floor(x) is x-0.5 on average.
import sys,struct,pickle; S=sys.argv[1]; sys.path.insert(0,S+'/pb')
import numpy as np
from coremltools.proto import Model_pb2 as M
D=S+'/m/VivoGAN/'
m=M.Model();m.ParseFromString(open(D+'model.mlmodel','rb').read())
blob=np.fromfile(D+'weights/weight.bin',np.uint8)
b=list(list(m.mlProgram.functions.values())[0].block_specializations.values())[0]
def shp(t): return [d.constant.size for d in t.tensorType.dimensions]
def val(v):
    s=shp(v.type)
    if v.HasField('blobFileValue'):
        o=v.blobFileValue.offset;_,_,n,off=struct.unpack('<IIQQ',blob[o:o+24].tobytes())
        return np.frombuffer(blob[off:off+n].tobytes(),np.float32).reshape(s).astype(np.float64)
    t=v.immediateValue.tensor;x=list(getattr(t,t.WhichOneof('value')).values)
    if isinstance(x[0],(str,bool)): return x[0]
    return np.array(x,np.float64).reshape(s)
C={};E={};nodes=[];FULL=65535.
class T:  # terms {base:(scale array [c])}, bias [c]
    def __init__(s,t,b): s.t=t;s.b=b
ch=lambda a:np.asarray(a,np.float64).reshape(-1)
base_info={'rgb':dict(c=32768.)}
E['rgb']=T({'rgb':np.ones(3)},np.zeros(3))
convs={}
for o in b.operations:
    n=o.outputs[0].name
    if o.type=='const': C[n]=val(o.attributes['val']);continue
    raw={k:[r.name if r.WhichOneof('binding')=='name' else r for r in v.arguments] for k,v in o.inputs.items()}
    def g(k):
        r=raw[k][0]
        if not isinstance(r,str): return val(r.value)
        return E[r] if r in E else C[r]
    t=o.type
    if t in('mul','add','sub'):
        x,y=g('x'),g('y')
        if t=='mul':
            if not isinstance(x,T): x,y=y,x
            y=ch(y); r=T({k:v*y for k,v in x.t.items()},x.b*y)
        else:
            q=1 if t=='add' else -1
            if not isinstance(y,T): r=T(dict(x.t),x.b+q*ch(y))
            else:
                d=dict(x.t)
                for k,v in y.t.items(): d[k]=d.get(k,0)+q*v
                d={k:v for k,v in d.items() if np.abs(v).max()>1e-9}
                r=T(d,x.b+q*y.b)
    elif t=='floor': x=g('x'); r=T(dict(x.t),x.b-0.5)
    elif t=='pad':
        x=g('x'); (k,a),=x.t.items(); assert np.allclose(a,1) and np.allclose(x.b,0)
        z=float(ch(g('constant_val'))[0]); base_info[n]=dict(c=z)
        nodes.append(dict(op='pad',out=n,x=k,zero=z)); r=T({n:np.ones(len(a))},np.zeros(len(a)))
    elif t=='conv':
        x=g('x');W=g('weight');sw=W.sum((2,3))
        if x.t:
            (k,a),=x.t.items(); key=(k,tuple(ch(g('strides'))),W.shape,)
            w=W*a[None,:,None,None]
            nodes.append(dict(op='conv',out=n,x=k,W=w,stride=int(ch(g('strides'))[0])))
            r=T({n:np.ones(len(W))},sw@np.broadcast_to(x.b,W.shape[1:2]))
        else: r=T({},sw@np.broadcast_to(x.b,W.shape[1:2]))
    elif t=='clip':
        x=g('x'); nodes.append(dict(op='clip',out=n,terms=x.t,bias=x.b)); c=max(len(v) for v in x.t.values()); r=T({n:np.ones(c)},np.zeros(c))
    elif t=='concat':
        xs=[E[v] for v in raw['values']]; nodes.append(dict(op='concat',out=n,x=[list(v.t)[0] for v in xs])); c=sum(len(v.b) for v in xs); r=T({n:np.ones(c)},np.zeros(c))
    elif t=='reshape':
        x=g('x');r=T(dict(x.t),x.b); sh=[int(v) for v in ch(g('shape'))]
        if len(sh)==4:
            (k,a),=x.t.items(); nodes.append(dict(op='shuffle',out=n,x=k)); r=T({n:np.ones(sh[1])},np.zeros(sh[1]))
    elif t=='transpose': r=g('x')
    else: raise Exception(t)
    E[n]=r
for q in nodes:
    if q['op']=='conv': print('conv',q['out'],q['x'],q['W'].shape,q['stride'])
    elif q['op']=='clip': print('clip',q['out'],{k:(round(float(np.median(v)),5),) for k,v in q['terms'].items()},'bias',np.round(np.broadcast_to(q['bias'],3 if len(q['bias'])<3 else len(q['bias']))[:3],1))
    else: print(q)
pickle.dump(nodes,open(S+'/nodes.pkl','wb'))
