import sys,pickle,warnings;warnings.filterwarnings('ignore');S=sys.argv[1]
import numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
L=pickle.load(open(S+'/layers.pkl','rb'))
@mb.program(input_specs=[mb.TensorSpec(shape=(1,3,544,544),dtype=types.fp16)],opset_version=ct.target.iOS16)
def prog(rgb):
    E={'rgb':mb.sub(x=mb.mul(x=rgb,y=np.float16(2)),y=np.float16(1))}
    for i,l in enumerate(L):
        if l['op']=='conv':
            p=1 if l['pad'] else 0
            y=mb.conv(x=E[l['x']],weight=l['W'].astype(np.float16),bias=l['b'].astype(np.float16),strides=[l['stride']]*2,pad_type='custom',pad=[p]*4)
            if l['lo']==0: y=mb.minimum(x=mb.relu(x=y),y=np.float16(l['hi']))
            else: y=mb.clip(x=y,alpha=np.float16(l['lo']),beta=np.float16(l['hi']))
            E[l['out']]=y
        elif l['op']=='concat': E[l['out']]=mb.concat(values=[E[k] for k in l['x']],axis=1)
        elif l['op']=='shuffle': E[l['out']]=mb.pixel_shuffle(x=E[l['x']],upscale_factor=2)
        else: return mb.mul(x=E[l['x']],y=np.float16(l['gain']),name='delta')
m=ct.convert(prog,convert_to='mlprogram',minimum_deployment_target=ct.target.iOS16,compute_precision=ct.precision.FLOAT16,inputs=[ct.TensorType(name='rgb',shape=(1,3,544,544),dtype=np.float16)],outputs=[ct.TensorType(name='delta',dtype=np.float16)])
m.short_description='Zoom restoration UNet, plain FP16 convolutions'
m.save(S+'/ZoomUNet.mlpackage')
from collections import Counter
print(Counter(o.op_type for o in m._mil_program.functions['main'].operations))
