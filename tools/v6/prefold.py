# 重みの前処理（端末でも同じ計算をする）: BN → Mul/Add、layer_scale を前の Conv に、すべて float32 で
import numpy as np, onnx
from onnx import helper, numpy_helper

def consts_to_inits(m):
    g=m.graph; keep=[]
    for n in g.node:
        if n.op_type=="Constant" and len(n.attribute)==1 and n.attribute[0].name=="value":
            t=onnx.TensorProto(); t.CopyFrom(n.attribute[0].t); t.name=n.output[0]; g.initializer.append(t)
        else: keep.append(n)
    del g.node[:]; g.node.extend(keep)

def bn_mul_add(gamma, beta, mean, var, eps):
    mul = (gamma / np.sqrt(var + np.float32(eps))).astype(np.float32)
    add = (beta - mean * mul).astype(np.float32)
    return mul, add

def fold_bn(m, recipes):
    g=m.graph; inits={i.name:i for i in g.initializer}; out=[]; n_done=0
    for n in g.node:
        if n.op_type!="BatchNormalization" or not all(x in inits for x in n.input[1:5]):
            out.append(n); continue
        eps=next((a.f for a in n.attribute if a.name=="epsilon"),1e-5)
        ga,be,me,va=[numpy_helper.to_array(inits[x]).astype(np.float32) for x in n.input[1:5]]
        mul,add=bn_mul_add(ga,be,me,va,eps)
        c=mul.shape[0]
        mn,an=n.name+"_ccm_mul",n.name+"_ccm_add"
        g.initializer.append(numpy_helper.from_array(mul.reshape(1,c,1,1),mn))
        g.initializer.append(numpy_helper.from_array(add.reshape(1,c,1,1),an))
        recipes.append({"op":"bn_mul","out":mn,"in":list(n.input[1:5]),"eps":float(np.float32(eps))})
        recipes.append({"op":"bn_add","out":an,"in":list(n.input[1:5]),"eps":float(np.float32(eps))})
        t=n.name+"_ccm_t"
        out.append(helper.make_node("Mul",[n.input[0],mn],[t],name=n.name+"_ccm_m"))
        out.append(helper.make_node("Add",[t,an],[n.output[0]],name=n.name+"_ccm_a"))
        n_done+=1
    del g.node[:]; g.node.extend(out); return n_done

def fold_conv_scale(m, recipes):
    """Conv → Mul(gamma[C]) を、重みと bias に gamma を掛けた Conv 1つに"""
    g=m.graph; inits={i.name:i for i in g.initializer}
    users={}
    for n in g.node:
        for i in n.input: users.setdefault(i,[]).append(n)
    by_out={o:n for n in g.node for o in n.output}
    drop=set(); done=0
    for mul in [n for n in g.node if n.op_type=="Mul"]:
        conv=by_out.get(mul.input[0])
        if conv is None or conv.op_type!="Conv" or mul.input[1] not in inits or len(users[mul.input[0]])!=1: continue
        if conv.input[1] not in inits or len(conv.input)<3 or conv.input[2] not in inits: continue
        gam=numpy_helper.to_array(inits[mul.input[1]]).astype(np.float32)
        W=numpy_helper.to_array(inits[conv.input[1]]).astype(np.float32); b=numpy_helper.to_array(inits[conv.input[2]]).astype(np.float32)
        co=W.shape[0]
        if gam.size!=co: continue
        gv=gam.reshape(co)
        wn,bn=conv.name+"_ccm_w",conv.name+"_ccm_b"
        g.initializer.append(numpy_helper.from_array((W*gv.reshape(co,1,1,1)).astype(np.float32),wn))
        g.initializer.append(numpy_helper.from_array((b*gv).astype(np.float32),bn))
        recipes.append({"op":"scale_w","out":wn,"in":[conv.input[1],mul.input[1]]})
        recipes.append({"op":"scale_b","out":bn,"in":[conv.input[2],mul.input[1]]})
        conv.input[1]=wn; conv.input[2]=bn; conv.output[0]=mul.output[0]
        drop.add(id(mul)); done+=1
    keep=[n for n in g.node if id(n) not in drop]
    del g.node[:]; g.node.extend(keep); return done
