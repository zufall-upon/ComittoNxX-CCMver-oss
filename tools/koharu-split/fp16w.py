# 定数の重み（BATCH_MATMUL・CONV_2D・FULLY_CONNECTED の2番目以降の入力）を FP16 に持ち替え、
# 前に DEQUANTIZE を挟む（LiteRT の標準の「FP16重み」形式。GPU はそのまま FP16 で読む）。
import sys, numpy as np, flatbuffers
sys.path.insert(0, sys.argv[3])
import schema_generated as S
buf=open(sys.argv[1],'rb').read()
m=S.ModelT.InitFromObj(S.Model.GetRootAsModel(buf,0))
g=m.subgraphs[0]
codes=m.operatorCodes
def code_of(bop):
    for i,c in enumerate(codes):
        if max(c.builtinCode, c.deprecatedBuiltinCode)==bop: return i
    c=S.OperatorCodeT(); c.builtinCode=bop; c.deprecatedBuiltinCode=min(bop,127); c.version=2 if bop==S.BuiltinOperator.DEQUANTIZE else 1
    codes.append(c); return len(codes)-1
targets={S.BuiltinOperator.BATCH_MATMUL,S.BuiltinOperator.CONV_2D,S.BuiltinOperator.FULLY_CONNECTED}
deq=code_of(S.BuiltinOperator.DEQUANTIZE)
produced={o for op in g.operators for o in op.outputs}
done={}; newops=[]; n=0; saved=0
for op in g.operators:
    c=codes[op.opcodeIndex]; bop=max(c.builtinCode,c.deprecatedBuiltinCode)
    if bop in targets:
        ins=list(op.inputs)
        for k in range(1,len(ins)):
            t=ins[k]
            if t<0 or t in produced: continue
            tt=g.tensors[t]
            if tt.type!=S.TensorType.FLOAT32: continue
            data=m.buffers[tt.buffer].data
            if data is None or len(data)<4096: continue
            if t not in done:
                a=np.frombuffer(bytes(bytearray(data)),np.float32)
                h=a.astype(np.float16)
                b=S.BufferT(); b.data=np.frombuffer(h.tobytes(),np.uint8); m.buffers.append(b)
                nt=S.TensorT(); nt.shape=list(tt.shape); nt.type=S.TensorType.FLOAT16; nt.buffer=len(m.buffers)-1; nt.name=(tt.name or b'w')+b'_fp16' if isinstance(tt.name,bytes) else str(tt.name)+'_fp16'
                g.tensors.append(nt); ni=len(g.tensors)-1
                d=S.OperatorT(); d.opcodeIndex=deq; d.inputs=[ni]; d.outputs=[t]
                newops.append(d)
                m.buffers[tt.buffer].data=None
                done[t]=1; n+=1; saved+=a.nbytes//2
    newops.append(op)
g.operators=newops
# DEQUANTIZE は最初にまとめて置く（出力がすぐ後の演算で使われるので順はそれで足りる）
deqs=[o for o in newops if o.opcodeIndex==deq and g.tensors[o.inputs[0]].type==S.TensorType.FLOAT16]
rest=[o for o in newops if not (o.opcodeIndex==deq and g.tensors[o.inputs[0]].type==S.TensorType.FLOAT16)]
g.operators=deqs+rest
b=flatbuffers.Builder(1<<20); b.Finish(m.Pack(b), file_identifier=b"TFL3")
open(sys.argv[2],'wb').write(b.Output()); print('weights fp16:',n,'saved MB',saved/1e6)
