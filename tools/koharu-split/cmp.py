import sys, time, numpy as np, onnxruntime as ort
from PIL import Image, ImageOps
from ai_edge_litert.interpreter import Interpreter
ref, tfl, dec, imgs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
S=768; TH=.35
M=np.array([.485,.456,.406],np.float32); SD=np.array([.229,.224,.225],np.float32)
def prep(im):
    im=im.convert('RGB').resize((S,S),Image.BILINEAR)
    a=(np.asarray(im,np.float32)/255.-M)/SD
    return np.ascontiguousarray(a.transpose(2,0,1)[None])
def dets(d,l):
    sg=1/(1+np.exp(-l[0])); out=[]
    for q in range(sg.shape[0]):
        c=int(sg[q].argmax())
        if sg[q,c]>TH: out.append((c,float(sg[q,c]),d[0,q]))
    return out
def iou(a,b):
    ax0,ay0,ax1,ay1=a[0]-a[2]/2,a[1]-a[3]/2,a[0]+a[2]/2,a[1]+a[3]/2
    bx0,by0,bx1,by1=b[0]-b[2]/2,b[1]-b[3]/2,b[0]+b[2]/2,b[1]+b[3]/2
    iw=max(0,min(ax1,bx1)-max(ax0,bx0)); ih=max(0,min(ay1,by1)-max(ay0,by0)); i=iw*ih
    return i/(a[2]*a[3]+b[2]*b[3]-i+1e-9)
def match(R,G):
    used=set(); ok=0; dmax=0
    for c,s,b in R:
        best=None
        for j,(c2,s2,b2) in enumerate(G):
            if j in used or c2!=c: continue
            v=iou(b,b2)
            if v>.7 and (best is None or v>best[0]): best=(v,j,s2)
        if best: used.add(best[1]); ok+=1; dmax=max(dmax,abs(best[2]-s))
    return ok, len(G)-len(used), dmax
ins=[]
for p in imgs:
    im=Image.open(p); ins += [prep(im), prep(ImageOps.mirror(im))]
r=ort.InferenceSession(ref, providers=["CPUExecutionProvider"])
D=ort.InferenceSession(dec, providers=["CPUExecutionProvider"]); dn=D.get_inputs()[0].name
it=Interpreter(tfl, num_threads=4); it.allocate_tensors()
ii=it.get_input_details()[0]; oi=it.get_output_details()[0]
tot=[0,0,0]; dm=0; ta=[]; tb=[]; tr=[]
for x in ins:
    t0=time.perf_counter(); rd,rl=r.run(None,{'input':x}); tr.append(time.perf_counter()-t0)
    xin = x if list(ii['shape'])==[1,3,S,S] else x.transpose(0,2,3,1)
    it.set_tensor(ii['index'],np.ascontiguousarray(xin)); t0=time.perf_counter(); it.invoke(); ta.append(time.perf_counter()-t0)
    f=it.get_tensor(oi['index'])
    if f.shape[-1]==256: f=f.transpose(0,3,1,2)
    t0=time.perf_counter(); gd,gl=D.run(None,{dn:np.ascontiguousarray(f)}); tb.append(time.perf_counter()-t0)
    R=dets(rd,rl); G=dets(gd,gl); ok,extra,d=match(R,G)
    tot[0]+=ok; tot[1]+=len(R); tot[2]+=extra; dm=max(dm,d)
print(f"ref {np.median(tr)*1000:.0f}ms  enc {np.median(ta)*1000:.0f}ms dec {np.median(tb)*1000:.0f}ms  一致 {tot[0]}/{tot[1]} 余分 {tot[2]} score差max {dm:.4f}")
