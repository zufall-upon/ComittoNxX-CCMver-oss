import onnx, numpy as np, sys
from onnx import helper, numpy_helper, shape_inference
m=onnx.load(sys.argv[1]); g=m.graph
mi=shape_inference.infer_shapes(m)
shp={vi.name:[d.dim_value for d in vi.type.tensor_type.shape.dim] for vi in list(mi.graph.value_info)+list(mi.graph.input)}
new=[]; k=0
for n in g.node:
    s=shp.get(n.input[0]) if n.op_type=='Transpose' else None
    perm=[list(a.ints) for a in n.attribute if a.name=='perm'] if n.op_type=='Transpose' else None
    if s and len(s)==5 and perm and perm[0]==[0,2,1,3,4]:
        a,b,c,d,e=s; k+=1
        c1=f'fix5_s{k}a'; c2=f'fix5_s{k}b'
        g.initializer.append(numpy_helper.from_array(np.array([a,b,c,d*e],np.int64),c1))
        g.initializer.append(numpy_helper.from_array(np.array([a,c,b,d,e],np.int64),c2))
        t1=f'fix5_{k}_r'; t2=f'fix5_{k}_t'
        new+= [helper.make_node('Reshape',[n.input[0],c1],[t1]),
               helper.make_node('Transpose',[t1],[t2],perm=[0,2,1,3]),
               helper.make_node('Reshape',[t2,c2],[n.output[0]])]
    else: new.append(n)
del g.node[:]; g.node.extend(new)
onnx.save(m,sys.argv[2]); print('fixed',k)
