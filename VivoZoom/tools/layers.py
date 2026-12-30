import sys,pickle; import numpy as np
S=sys.argv[1]; nodes=pickle.load(open(S+'/nodes.pkl','rb'))
K=4096.; F=65535.
# info per base: value = K*t + zero ; optional per-channel affine alias to another base
layers=[];alias={'rgb':('rgb',np.ones(3),np.zeros(3))}  # name -> (norm tensor, scale, offset) value = scale*K*t + offset
alias['rgb']=('rgb',np.full(3,32767.5/K),np.full(3,32767.5))  # rgb normalised to -1..1
conv={};groups={}
def bc(v,n): return np.broadcast_to(np.asarray(v,float),n).copy()
for q in nodes:
    o=q['op']
    if o=='pad': alias[q['out']]=alias[q['x']]+(q['zero'],)
    elif o=='conv':
        a=alias[q['x']]; pad=len(a)>3; W=q['W']; assert pad==(W.shape[2]==3)
        w=W*(a[1]*K)[None,:,None,None]; bias=W.sum((2,3))@a[2]
        if pad: assert np.allclose(a[2],a[3],atol=8),(q,a[2]-a[3])
        conv[q['out']]=(a[0],w,bias,q['stride'],pad)
    elif o=='clip':
        t=q['terms']
        if len(t)==2:
            layers.append(dict(op='final',x=alias['vivo_quant_2481'][0])); f=t; fb=q['bias']; break
        (k,g),=t.items()
        if k in conv:
            x,w,b0,st,pad=conv[k]; n=len(w); g=bc(g,n); b=bc(q['bias'],n)+g*b0
            z=32768. if q['out'] in('vivo_quant_2495','vivo_quant_2481') else 0.
            layers.append(dict(op='conv',out=q['out'],x=x,W=w*g[:,None,None,None]/K,b=(b-z)/K,stride=st,pad=pad,lo=(0-z)/K,hi=(F-z)/K))
            alias[q['out']]=(q['out'],np.ones(n),np.full(n,z))
        else:
            a=alias[k]; n=len(a[1]); g=bc(g,n); b=bc(q['bias'],n)
            alias[q['out']]=(a[0],a[1]*g,a[2]*g+b)
    elif o=='concat':
        xs=[alias[x] for x in q['x']]; alias[q['out']]=(q['out'],np.concatenate([x[1] for x in xs]),np.concatenate([x[2] for x in xs]))
        layers.append(dict(op='concat',out=q['out'],x=[x[0] for x in xs]))
    elif o=='shuffle':
        a=alias[q['x']]; n=len(a[1])//4; layers.append(dict(op='shuffle',out=q['out'],x=a[0])); alias[q['out']]=(q['out'],a[1][:n],a[2][:n])
# merge the parallel 1x1 convs that feed a pixel shuffle and put channels into standard shuffle order
by={l['out']:l for l in layers if 'out' in l}; drop=set()
for l in layers:
    if l['op']!='shuffle': continue
    p=by[l['x']]; src=[by[x] for x in p['x']] if p['op']=='concat' else [p]
    assert len({s['x'] for s in src})==1
    W=np.concatenate([s['W'] for s in src]);b=np.concatenate([s['b'] for s in src]);c=len(W)//4
    idx=np.arange(4*c).reshape(4,c).T.reshape(-1); t=src[0]
    for s in src[1:]: drop.add(s['out'])
    if p['op']=='concat': drop.add(p['out'])
    t.update(W=W[idx],b=b[idx]); l['x']=t['out']
layers=[l for l in layers if l.get('out') not in drop]
# output = residual in 0..1 RGB units: restored01 = ((v-32768)*q+1)/2
q=5.0324284529779106e-05
gain=float(np.ravel(f['vivo_quant_2481'])[0])*K*q/2; rg=float(np.ravel(f['rgb'])[0])*32767.5*q/2*2
print('rgb gain',rg,'delta gain',gain,'const',((float(np.ravel(fb)[0])+.60641*32767.5+.70636*32768)-32768)*q/2)
for l in layers:
    if l['op']=='conv': print(l['out'],l['W'].shape,'|W| %.2e..%.2f'%(np.abs(l['W']).max(),np.abs(l['W']).sum((1,2,3)).max()),'b %.2f'%np.abs(l['b']).max(),l['lo'],round(l['hi'],2))
layers[-1]['gain']=gain
pickle.dump(layers,open(S+'/layers.pkl','wb'))
