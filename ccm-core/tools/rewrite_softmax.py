# Usage: python3 rewrite_softmax.py in.onnx out.onnx E   (E = Exp/ReduceSum/Div form, used for colorunet-int8-sm.onnx)
import onnx, sys
from onnx import helper, numpy_helper
import numpy as np
mode=sys.argv[3]
m=onnx.load(sys.argv[1])
g=m.graph
nodes=list(g.node)
for idx,n in enumerate(nodes):
  if n.op_type=='Softmax' and n.name=='/Softmax':
    ax=[a.i for a in n.attribute if a.name=='axis'][0]; print('axis',ax, 'opset',[o.version for o in m.opset_import])
    x=n.input[0]; y=n.output[0]
    if mode=='T':
      new=[helper.make_node('Transpose',[x],[x+'_t'],perm=[0,2,3,1],name='/SmT1'),
           helper.make_node('Softmax',[x+'_t'],[y+'_t'],axis=-1,name='/SmS'),
           helper.make_node('Transpose',[y+'_t'],[y],perm=[0,3,1,2],name='/SmT2')]
    else:
      new=[helper.make_node('ReduceMax',[x],[x+'_mx'],axes=[ax],keepdims=1,name='/SmMax') if m.opset_import[0].version<18 else
           helper.make_node('ReduceMax',[x,'sm_axes'],[x+'_mx'],keepdims=1,name='/SmMax'),
           helper.make_node('Sub',[x,x+'_mx'],[x+'_s'],name='/SmSub'),
           helper.make_node('Exp',[x+'_s'],[x+'_e'],name='/SmExp'),
           helper.make_node('ReduceSum',[x+'_e','sm_axes'],[x+'_sum'],keepdims=1,name='/SmSum'),
           helper.make_node('Div',[x+'_e',x+'_sum'],[y],name='/SmDiv')]
      g.initializer.append(numpy_helper.from_array(np.array([ax],np.int64),'sm_axes'))
    g.node.remove(n)
    for k,nn in enumerate(new): g.node.insert(idx+k,nn)
    break
onnx.save(m,sys.argv[2])
