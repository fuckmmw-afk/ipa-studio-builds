# Emits two public x4 networks as plain FP16 Core ML models.
# gen: Real-ESRGAN realesr-general-x4v3 (BSD-3), plk: PLKSR-Rep, NTIRE 2026 mobile SR winner (MIT)
import sys,numpy as np,coremltools as ct;from coremltools.converters.mil import Builder as mb;from nets import *
kind,W,H,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
n=lambda t:t.numpy().astype(np.float32)
def conv(x,m):return mb.conv(x=x,weight=n(m.weight),bias=n(m.bias) if m.bias is not None else None,pad_type='custom',pad=[m.padding[0]]*4)
def build(x):
    if kind=='gen':
        b=gen(1.).body;y=x
        for m in b:y=conv(y,m) if isinstance(m,nn.Conv2d) else mb.prelu(x=y,alpha=n(m.weight))
        base=np.zeros((48,3,1,1),np.float32)
        for i in range(48):base[i,i//16]=1
        y=mb.add(x=y,y=mb.conv(x=x,weight=base,pad_type='valid'))
    else:
        m=plk();y=conv(x,m.h)
        for b in m.f:
            z=conv(mb.gelu(x=conv(y,b.a),mode='EXACT'),b.b)
            p,q=mb.split(x=z,split_sizes=[16,48],axis=1);z=mb.concat(values=[conv(p,b.lk),q],axis=1)
            y=mb.add(x=y,y=conv(mb.mul(x=z,y=mb.sigmoid(x=conv(z,b.at))),b.r))
        y=mb.add(x=conv(y,m.t),y=conv(x,m.up))
    return mb.mul(x=mb.clip(x=mb.pixel_shuffle(x=y,upscale_factor=4),alpha=0.,beta=1.),y=255.,name='large')
prog=mb.program(input_specs=[mb.TensorSpec(shape=(1,3,H,W))],opset_version=ct.target.iOS16)(lambda image:build(image))
q=ct.convert(prog,convert_to='mlprogram',inputs=[ct.ImageType(name='image',shape=(1,3,H,W),scale=1/255.,color_layout=ct.colorlayout.BGR if 0 else ct.colorlayout.RGB)],outputs=[ct.ImageType(name='large',color_layout=ct.colorlayout.RGB)],compute_precision=ct.precision.FLOAT16,minimum_deployment_target=ct.target.iOS16)
q.save(out)
# coremltools drops the image output for hand-built programs, so it is declared here
spec=q.get_spec();t=spec.description.output[0].type;t.ClearField('multiArrayType');t.imageType.width=W*4;t.imageType.height=H*4
t.imageType.colorSpace=ct.proto.FeatureTypes_pb2.ImageFeatureType.RGB
import shutil;tmp=out+'.tmp.mlpackage';shutil.move(out,tmp);ct.models.MLModel(spec,weights_dir=tmp+'/Data/com.apple.CoreML/weights',skip_model_load=True).save(out);shutil.rmtree(tmp)
from collections import Counter
print(out,Counter(o.type for o in q.get_spec().mlProgram.functions['main'].block_specializations['CoreML6' if 'CoreML6' in q.get_spec().mlProgram.functions['main'].block_specializations else list(q.get_spec().mlProgram.functions['main'].block_specializations)[0]].operations if o.type!='const'))
