# exact run on a real tile; per-tensor mean/std of every clip output
from sd import *;import pickle,sd
from PIL import Image
st={}
import mil
orig=mil.Net
class N(orig):
    def __init__(s,p):super().__init__(p);s.p=p.split('/')[-1].replace('.mlpackage','')
    def __call__(s,x):
        d=st.setdefault(s.p,{})
        def hk(i,t,n,a,E):
            for k in n:
                v=E[k]
                if t in('clip','conv','matmul','gather') : v=v.float();d[k]=(float(v.mean()),float(v.std()),float(v.min()),float(v.max()))
        r=super().__call__(x,hk);d['__in']=(float(x.mean()),float(x.std()));np.save(f'exact/{s.p}.npy',r.numpy().astype(np.uint16));return r
sd.Net=N
import os;os.makedirs('exact',exist_ok=True)
t=np.asarray(Image.open('shots/h1_in.png'))/255.
o=sd.sd('highratio',t);np.save('exact/out.npy',o);pickle.dump(st,open('stats.pkl','wb'));print('ok',len(st))
