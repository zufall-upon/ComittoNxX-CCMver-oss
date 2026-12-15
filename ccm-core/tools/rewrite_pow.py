# Usage: python3 rewrite_pow.py in.onnx out.onnx   (Pow with a fractional constant exponent -> Exp(Log(x)*p))
import onnx, sys, numpy as np
from onnx import helper, numpy_helper
m=onnx.load(sys.argv[1]); g=m.graph
consts={}
for n in g.node:
  if n.op_type=='Constant':
    for a in n.attribute:
      if a.name=='value': consts[n.output[0]]=numpy_helper.to_array(a.t)
consts.update({i.name:numpy_helper.to_array(i) for i in g.initializer})
nodes=list(g.node); out=[]; k=0
for n in nodes:
  if n.op_type=='Pow' and n.input[1] in consts:
    p=float(consts[n.input[1]])
    if p not in (2.0,3.0):
      x=n.input[0]; y=n.output[0]; c=f'pow_exp_{k}'; k+=1
      g.initializer.append(numpy_helper.from_array(np.array(p,np.float32),c))
      out+=[helper.make_node('Log',[x],[y+'_log'],name=n.name+'_log'),
            helper.make_node('Mul',[y+'_log',c],[y+'_m'],name=n.name+'_mul'),
            helper.make_node('Exp',[y+'_m'],[y],name=n.name+'_exp')]
      continue
  out.append(n)
del g.node[:]; g.node.extend(out); print('rewrote',k)
onnx.save(m,sys.argv[2])
