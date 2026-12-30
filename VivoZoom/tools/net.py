import pickle,torch,torch.nn.functional as F,numpy as np
def load(S): 
    L=pickle.load(open(S+'/layers.pkl','rb'))
    for l in L:
        if l['op']=='conv': l['W']=torch.tensor(l['W'],dtype=torch.float32);l['b']=torch.tensor(l['b'],dtype=torch.float32)
    return L
def run(L,x,half=False):  # x: 0..1 NCHW -> delta 0..1
    h=(lambda t:t.half().float()) if half else (lambda t:t)
    E={'rgb':h(x*2-1)}
    for l in L:
        if l['op']=='conv': E[l['out']]=h(F.conv2d(E[l['x']],h(l['W']),h(l['b']),l['stride'],1 if l['pad'] else 0)).clamp(l['lo'],l['hi'])
        elif l['op']=='concat': E[l['out']]=torch.cat([E[k] for k in l['x']],1)
        elif l['op']=='shuffle': E[l['out']]=F.pixel_shuffle(E[l['x']],2)
        else: return h(E[l['x']]*l['gain'])
