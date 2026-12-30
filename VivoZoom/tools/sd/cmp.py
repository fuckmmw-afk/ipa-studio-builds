import sys,numpy as np
from PIL import Image
def low(a,r):
    p=np.pad(a,((r,r),(r,r),(0,0)),mode='reflect');f=lambda q,ax:None
    v=(p[:-2*r]+2*p[r:-r]+p[2*r:])/4;return (v[:,:-2*r]+2*v[:,r:-r]+v[:,2*r:])/4
def fuse(src,res):
    a=src-res
    for r in(1,2,4,8,16):a=low(a,r)
    return (res+a).clip(0,1)
if __name__=='__main__':
    n=sys.argv[1];s=np.asarray(Image.open(n+'_in.png'))/255.;o=np.asarray(Image.open(n+'_sd.png'))/255.;f=fuse(s,o)
    print('mean colour shift raw',((o-s).mean((0,1))*255).round(2),'fused',((f-s).mean((0,1))*255).round(2),'abs',np.abs(f-s).mean()*255)
    Image.fromarray((f*255+.5).astype(np.uint8)).save(n+'_fused.png')
    Image.fromarray((np.concatenate([s,f],0)*255+.5).astype(np.uint8)).resize((1280,1920),Image.LANCZOS).save(n+'_cmp.png')
