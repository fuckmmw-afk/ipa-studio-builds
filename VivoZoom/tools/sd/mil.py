import sys,struct,json,os; S='/tmp/claude-0/-root-rc/b4d7d1c0-1f55-54d9-a5e9-594260e05432/scratchpad'; sys.path.insert(0,S+'/pb')
import numpy as np,torch,torch.nn.functional as F
from coremltools.proto import Model_pb2 as M, MIL_pb2 as P
torch.set_grad_enabled(False)
NT={'FLOAT32':np.float32,'FLOAT16':np.float16,'INT32':np.int32,'INT8':np.int8,'UINT8':np.uint8,'INT16':np.int16,'UINT16':np.uint16,'BOOL':np.bool_}
class Net:
    def __init__(s,pkg):
        d=pkg+'/Data/com.apple.CoreML/';m=M.Model();m.ParseFromString(open(d+'model.mlmodel','rb').read())
        w=d+'weights/weight.bin';s.blob=np.memmap(w,np.uint8,'r') if os.path.exists(w) and os.path.getsize(w) else None
        b=list(list(m.mlProgram.functions.values())[0].block_specializations.values())[0]
        s.C={};s.O=[];s.Q={}
        for o in b.operations:
            if o.type=='const': s.C[o.outputs[0].name]=s.val(o.attributes['val']);continue
            if o.type.startswith('constexpr'):
                assert o.type=='constexpr_affine_dequantize',o.type
                g=lambda k:(s.val(o.attributes[k]) if k in o.attributes else (lambda r:s.C[r.name] if r.WhichOneof('binding')=='name' else s.val(r.value))(o.inputs[k].arguments[0]))
                q=g('quantized_data').float();sc,z,ax=g('scale'),g('zero_point'),g('axis')
                sh=[1]*q.dim();ax=int(ax);f=lambda t:t.float().reshape([-1 if i==ax else 1 for i in range(q.dim())]) if torch.is_tensor(t) and t.numel()>1 else float(t)
                s.C[o.outputs[0].name]=(q-f(z))*f(sc);s.Q[o.outputs[0].name]=(g('quantized_data'),sc,z,ax);continue
            A=lambda r:r.name if r.WhichOneof('binding')=='name' else ('#',s.val(r.value))
            s.O.append((o.type,[x.name for x in o.outputs],{k:[A(r) for r in v.arguments] for k,v in o.inputs.items()}))
        s.out=list(b.outputs);s.last={}
        for i,(t,n,a) in enumerate(s.O):
            for v in a.values():
                for x in v:
                    if isinstance(x,str): s.last[x]=i
    def val(s,v):
        t=v.type.tensorType;sh=[d.constant.size for d in t.dimensions];ty=P.DataType.Name(t.dataType)
        if v.HasField('blobFileValue'):
            o=v.blobFileValue.offset;_,_,n,off=struct.unpack('<IIQQ',bytes(s.blob[o:o+24]));a=np.frombuffer(bytes(s.blob[off:off+n]),NT[ty]).reshape(sh)
        else:
            q=v.immediateValue.tensor;k=q.WhichOneof('value')
            if k=='bytes': a=np.frombuffer(q.bytes.values,NT[ty]).reshape(sh)
            else:
                x=list(getattr(q,k).values)
                if k in('strings','bools'): return x[0]
                if k in('ints','longInts'): return x if sh else x[0]
                if ty=='FLOAT16' and k=='bytes': pass
                a=np.array(x,np.float32).reshape(sh)
        return torch.from_numpy(np.array(a,np.float32) if ty=='FLOAT16' else np.array(a))
    def __call__(s,x,hook=None,multi=False):
        E=dict(x) if isinstance(x,dict) else {'codes':x,'rgb':x}
        for i,(t,n,a) in enumerate(s.O):
            G=lambda k:[(y[1] if isinstance(y,tuple) else E[y] if y in E else s.C[y]) for y in a[k]]
            g=lambda k,d=None:G(k)[0] if k in a else d
            X=g('x')
            if t=='mul':r=X*g('y')
            elif t=='add':r=X+g('y')
            elif t=='sub':r=X-g('y')
            elif t=='maximum':r=torch.maximum(X,torch.as_tensor(g('y')))
            elif t=='floor':r=X.floor()
            elif t=='round':r=X.round()
            elif t=='identity':r=X
            elif t=='clip':r=X.clamp(float(g('alpha')),float(g('beta')))
            elif t=='pad':
                p=g('pad');q=[]
                for d in range(len(p)//2-1,-1,-1):q+=p[2*d:2*d+2]
                r=F.pad(X,q,value=float(g('constant_val',0)))
            elif t=='conv':
                pt=g('pad_type')
                if pt=='custom':p=g('pad');X=F.pad(X,[p[2],p[3],p[0],p[1]])
                else:assert pt=='valid',pt
                r=F.conv2d(X,g('weight'),g('bias'),g('strides',[1,1]),0,g('dilations',[1,1]),g('groups',1))
            elif t=='reshape':r=X.reshape(g('shape'))
            elif t=='transpose':r=X.permute(g('perm'))
            elif t=='concat':r=torch.cat(G('values'),g('axis'))
            elif t=='split':r=torch.split(X,g('split_sizes') if 'split_sizes' in a else X.shape[g('axis')]//g('num_splits'),g('axis'))
            elif t=='matmul':
                Y=g('y');X=X.transpose(-1,-2) if g('transpose_x') else X;Y=Y.transpose(-1,-2) if g('transpose_y') else Y;r=X@Y
            elif t=='softmax':r=X.softmax(g('axis'))
            elif t=='reduce_mean':r=X.mean(g('axes'),keepdim=bool(g('keep_dims')))
            elif t=='reduce_sum':r=X.sum(g('axes'),keepdim=bool(g('keep_dims')))
            elif t=='rsqrt':r=(X+float(g('epsilon',0))).rsqrt()
            elif t=='gelu':m=g('mode','EXACT');r=F.gelu(X,approximate='none' if m=='EXACT' else 'tanh')
            elif t in('upsample_nearest_neighbor',):r=F.interpolate(X,scale_factor=(float(g('scale_factor_height')),float(g('scale_factor_width'))),mode='nearest')
            elif t=='relu':r=X.relu()
            elif t=='square':r=X*X
            elif t=='tanh':r=X.tanh()
            elif t=='silu':r=F.silu(X)
            elif t=='cast':r=X.to({'int32':torch.int32,'float16':torch.float32,'fp16':torch.float32,'fp32':torch.float32,'float32':torch.float32}.get(g('dtype'),torch.int64 if 'int' in g('dtype') else torch.float32))
            elif t=='gather':
                assert not g('batch_dims',0);ax=int(g('axis',0));I=torch.as_tensor(g('indices')).long();r=torch.index_select(X,ax,I.flatten()).reshape(*X.shape[:ax],*I.shape,*X.shape[ax+1:])
            else:raise Exception(t)
            for k,v in zip(n,r if isinstance(r,(tuple,list)) else [r]):E[k]=v
            if hook:hook(i,t,n,a,E)
            r=X=None
            for v in a.values():
                for y in v:
                    if isinstance(y,str) and s.last[y]==i and y not in s.out:E.pop(y,None)
        return {k:E[k] for k in s.out} if multi else E[s.out[0]]
