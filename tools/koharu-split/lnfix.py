import onnx, onnxruntime as ort, numpy as np, sys, gc, math
from onnx import helper, numpy_helper
from PIL import Image
src,dst=sys.argv[1],sys.argv[2]; imgs=sys.argv[3:]
base=onnx.load(src)
lns=[n for n in base.graph.node if n.op_type=='LayerNormalization']
names=list(dict.fromkeys(n.input[0] for n in lns))
M=np.array([.485,.456,.406],np.float32); SD=np.array([.229,.224,.225],np.float32)
ins=[]
from PIL import ImageOps
for p in imgs:
    im=Image.open(p).convert('RGB')
    for j in (im, ImageOps.mirror(im)):
        a=(np.asarray(j.resize((768,768),Image.BILINEAR),np.float32)/255-M)/SD
        ins.append(a.transpose(2,0,1)[None].copy())
mx={}
for i in range(0,len(names),40):
    ch=names[i:i+40]; m=onnx.ModelProto(); m.CopyFrom(base); del m.graph.output[:]
    for n in ch: m.graph.output.append(helper.make_tensor_value_info(n,1,None))
    s=ort.InferenceSession(m.SerializeToString())
    for x in ins:
        for n,o in zip(ch,s.run(ch,{'input':x})):
            d=o-o.mean(axis=-1,keepdims=True)  # LN は最後の軸
            mx[n]=max(mx.get(n,0),float(np.abs(d).max()))
    del s; gc.collect()
k_of={n:max(1,2**math.ceil(math.log2(v/64))) for n,v in mx.items()}
new=[];cnt=0
for node in base.graph.node:
    if node.op_type=='LayerNormalization' and k_of[node.input[0]]>1:
        k=k_of[node.input[0]]; cnt+=1
        c=f'lnfix_k{cnt}'; base.graph.initializer.append(numpy_helper.from_array(np.array(1.0/k,np.float32),c))
        t=node.input[0]+f'_div{k}_{cnt}'
        new.append(helper.make_node('Mul',[node.input[0],c],[t]))
        node.input[0]=t
        for a in node.attribute:
            if a.name=='epsilon': a.f=a.f/(k*k)
    new.append(node)
del base.graph.node[:]; base.graph.node.extend(new)
onnx.save(base,dst)
print('LN',len(lns),'scaled',cnt, 'max', sorted(mx.values())[-5:])
