import onnx, numpy as np, sys
from onnx import numpy_helper, helper
m=onnx.load(sys.argv[1]); g=m.graph; new=[]; n=0
for init in list(g.initializer):
    a=numpy_helper.to_array(init)
    if a.dtype!=np.float32 or a.size<1024: continue
    name=init.name; h=numpy_helper.from_array(a.astype(np.float16), name+'_f16')
    g.initializer.remove(init); g.initializer.append(h)
    new.append(helper.make_node('Cast',[name+'_f16'],[name],to=onnx.TensorProto.FLOAT)); n+=1
nodes=list(g.node); del g.node[:]; g.node.extend(new+nodes)
onnx.save(m,sys.argv[2]); print('cast',n)
