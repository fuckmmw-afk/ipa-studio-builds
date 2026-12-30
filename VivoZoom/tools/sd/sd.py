import sys,json,time;sys.path.insert(0,'.');from mil import *
D=S+'/vivo/SDTests/';_c={}
par={'base':(38402,0.00011922608246095479,33742,8.852611063048244e-05,37007,0.00013456420856527984,8161,2.253347156511154e-05),'highratio':(32352,0.00012155278091086075,34807,0.00014950873446650803,30509,0.00012982514454051852,7980,1.9475597582641058e-05)}
def sd(profile,rgb,log=False):  # rgb HxWx3 0..1 480x640
    a=par[profile];x=torch.from_numpy((rgb.transpose(2,0,1)*65535).astype(np.int64).astype(np.float32))[None]
    enc=Net(D+profile+'_encoder.mlpackage')(x);x=enc;plan=json.load(open(D+f'Programs/{profile}/plan.json'));saved={p['concat'] for p in plan if p['concat'] is not None};live={}
    for p in plan:
        t=time.time()
        if p['concat'] is not None:
            k,q=live.pop(p['concat']);i=p['input_q'];x=torch.cat([x,((k-q[0])*q[1]/i[1]+i[0]).round().clamp(0,65535)],1)
        x=Net(D+f"Programs/{profile}/SD{p['k']}.mlpackage")(x)
        if p['k'] in saved:live[p['k']]=(x,p['output_q'])
        if log:print(p['k'],p['kind'],round(time.time()-t,1),flush=True)
    al=.7537;y=((enc-a[0])*a[1]-(1-al)**.5*(x-a[2])*a[3])/al**.5;y=(y/a[5]+a[4]+.5).clamp(0,65535).floor()
    o=Net(D+profile+'_decoder.mlpackage')(y);return ((o-a[6])*a[7]).clamp(0,1)[0].numpy().transpose(1,2,0)
if __name__=='__main__':
    p=sys.argv[1];i=np.arange(921600);x=((i%256)*257).reshape(480,640,3)
    t=time.time();o=sd(p,(x+.5)/65535,True);r=np.fromfile(D+p+'.synthetic.u16',np.uint16).reshape(3,480,640).transpose(1,2,0)
    e=((r-par[p][6])*par[p][7]).clip(0,1);print('parity MAE/255',np.abs(o-e).mean()*255,'sec',time.time()-t)
