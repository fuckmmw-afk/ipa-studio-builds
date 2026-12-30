import torch,torch.nn as nn,torch.nn.functional as F
torch.set_grad_enabled(False);torch.set_num_threads(2)
c3=lambda a,b:nn.Conv2d(a,b,3,1,1)
class Block(nn.Module):
    def __init__(s,d=64):
        super().__init__();s.a=c3(d,2*d);s.b=c3(2*d,d);s.lk=nn.Conv2d(16,16,17,1,8);s.at=c3(d,d);s.r=nn.Conv2d(d,d,1)
    def forward(s,x):
        y=s.b(F.gelu(s.a(x)));y=torch.cat([s.lk(y[:,:16]),y[:,16:]],1);return x+s.r(y*torch.sigmoid(s.at(y)))
class Plk(nn.Module):
    def __init__(s):
        super().__init__();s.h=c3(3,64);s.f=nn.Sequential(*[Block() for _ in range(12)]);s.t=c3(64,48);s.up=nn.Conv2d(3,48,1,bias=False)
        w=torch.zeros(48,3,1,1)
        for i in range(48):w[i,i//16]=1
        s.up.weight.data=w
    def forward(s,x):return F.pixel_shuffle(s.t(s.f(s.h(x)))+s.up(x),4)
def plk(path='plk.pth'):
    p=torch.load(path,map_location='cpu',weights_only=True)['params_ema'];m=Plk();d=m.state_dict()
    def put(k,o):
        for q in('weight','bias'):d[f'{k}.{q}']=p[f'{o}.{q}']
    put('h','feats.0');put('t','feats.13')
    for i in range(12):
        o=f'feats.{i+1}';put(f'f.{i}.lk',o+'.lk.conv');put(f'f.{i}.at',o+'.attn.f.0');put(f'f.{i}.r',o+'.refine')
        for n,c in(('a','conv1'),('b','conv2')):
            z=f'{o}.channe_mixer.{c}.rbr_';d[f'f.{i}.{n}.weight']=p[z+'dense.weight']+F.pad(p[z+'1x1.weight'],(1,1,1,1));d[f'f.{i}.{n}.bias']=p[z+'dense.bias']+p[z+'1x1.bias']
    m.load_state_dict(d);return m.eval()
class Gen(nn.Module):
    def __init__(s):
        super().__init__();l=[c3(3,64),nn.PReLU(64)]
        for _ in range(32):l+=[c3(64,64),nn.PReLU(64)]
        s.body=nn.Sequential(*l,c3(64,48))
    def forward(s,x):return F.pixel_shuffle(s.body(x),4)+F.interpolate(x,scale_factor=4,mode='nearest')
def gen(dn=.5):
    a,b=(torch.load(f,map_location='cpu',weights_only=True)['params'] for f in('gen.pth','wdn.pth'));m=Gen();m.load_state_dict({k:dn*a[k]+(1-dn)*b[k] for k in a});return m.eval()
