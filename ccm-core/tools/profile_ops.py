# Usage: python3 profile_ops.py model.onnx gw gh sw sh   (per-op time with ORT profiling, 4 threads)
import onnxruntime as ort, numpy as np, json, sys, collections, time
m=sys.argv[1]; gw,gh,sw,sh=[int(x) for x in sys.argv[2:6]]
so=ort.SessionOptions(); so.enable_profiling=True; so.intra_op_num_threads=4
so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
s=ort.InferenceSession(m,so,providers=['CPUExecutionProvider'])
for i in s.get_inputs(): print(i.name,i.shape,i.type)
feed={'gray':np.random.rand(1,1,gh,gw).astype(np.float32),'small':np.random.rand(1,1,sh,sw).astype(np.float32),
 'tokens':np.zeros((1,64,256),np.float32),'brake':np.ones((1,),np.float32)}
for k in range(2):
  t=time.time(); s.run(None,feed); print('run',time.time()-t)
p=s.end_profiling(); ev=json.load(open(p))
agg=collections.Counter(); cnt=collections.Counter(); tot=0
for e in ev:
  if e.get('cat')=='Node' and e['name'].endswith('_kernel_time'):
    op=e['args'].get('op_name'); agg[op]+=e['dur']; cnt[op]+=1; tot+=e['dur']
for op,d in agg.most_common(15): print(f"{op:28s} {d/1e3/2:8.1f}ms {100*d/tot:5.1f}% n={cnt[op]//2}")
