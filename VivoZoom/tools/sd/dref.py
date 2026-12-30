from irrun import *;from cmp import fuse
O='vivo/VivoZoom/Tests/';s=np.fromfile(O+'photo.rgb',np.uint8).reshape(720,900,3)[100:580,130:770]/255.
IR,out,_=pickle.load(open('ir.pkl','rb'));y,h=run(IR,out,s,True);o=(fuse(s,y.clip(0,1))*255).round().astype(np.uint8);o.tofile(O+'detail.rgb')
print('ref change',np.abs(o/255.-s).mean()*255,h[:3])

BI.sort(reverse=True);print('largest input offsets / std',[(round(a,1),round(b,1),n) for a,b,n in BI[:8]])
