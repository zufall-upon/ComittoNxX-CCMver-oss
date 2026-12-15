# V6 → GPU 用 .tfl を作り、同時に「重みを抜いた雛形」と「重みの埋め方」を作る（クラウド側の道具）
import sys, os, json, subprocess, shutil, itertools, hashlib, struct
import numpy as np, onnx, onnxsim
from onnx import numpy_helper
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v6_to_tflite as v
import prefold as pf
from tensorflow.lite.python import schema_py_generated as S
SIDE = 512

def fix_shapes(m):
    shapes = {"L_bw": [1, 1, SIDE, SIDE], "sam_level0": [1, 256, SIDE // 16, SIDE // 16], "sam_level1": [1, 256, SIDE // 32, SIDE // 32], "wd14_embedding": [1, 1024]}
    for i in m.graph.input:
        if i.name not in shapes: raise SystemExit("V6 ではないモデル: " + i.name)
        for d, x in zip(i.type.tensor_type.shape.dim, shapes[i.name]): d.ClearField("dim_param"); d.dim_value = x
    for o in m.graph.output:
        for d, x in zip(o.type.tensor_type.shape.dim, [1, 3, SIDE, SIDE]): d.ClearField("dim_param"); d.dim_value = x

def crd_recipes(m, recipes):
    """crd_to_dcr を、元の重みを書き換えずに新しい名前で（端末で同じ並べ替えをする）"""
    g = m.graph; inits = {i.name: i for i in g.initializer}
    by_out = {o: n for n in g.node for o in n.output}
    done = 0
    for d in [n for n in g.node if n.op_type == "DepthToSpace"]:
        mode = next((a for a in d.attribute if a.name == "mode"), None)
        if mode is None or mode.s != b"CRD": continue
        conv = by_out.get(d.input[0])
        if conv is None or conv.op_type != "Conv": continue
        r = next(a.i for a in d.attribute if a.name == "blocksize")
        for k in (1, 2):
            if len(conv.input) <= k: continue
            A = numpy_helper.to_array(inits[conv.input[k]])
            c = A.shape[0] // (r * r)
            idx = np.array([cc * r * r + bb for bb in range(r * r) for cc in range(c)])
            name = conv.input[k] + "_ccm_dcr"
            g.initializer.append(numpy_helper.from_array(A[idx], name))
            recipes.append({"op": "dcr", "out": name, "in": [conv.input[k]], "r": int(r)})
            conv.input[k] = name
        mode.s = b"DCR"; done += 1
    return done

def gate_recipes(m, recipes):
    """Sigmoid(重み)*a+b と c-その値（onnxsim が定数に畳む）を、端末でも計算する"""
    g = m.graph; inits = {i.name for i in g.initializer}
    by_out = {o: n for n in g.node for o in n.output}
    users = {}
    for n in g.node:
        for i in n.input: users.setdefault(i, []).append(n)
    def const(name):
        n = by_out.get(name)
        if n is not None and n.op_type == "Constant":
            a = numpy_helper.to_array(n.attribute[0].t)
            if a.size == 1: return float(a.astype(np.float32).ravel()[0])
        return None
    for sg in [n for n in g.node if n.op_type == "Sigmoid" and n.input[0] in inits]:
        for mul in users.get(sg.output[0], []):
            if mul.op_type != "Mul": continue
            a = const(mul.input[1] if mul.input[0] == sg.output[0] else mul.input[0])
            for add in users.get(mul.output[0], []):
                if add.op_type != "Add": continue
                b = const(add.input[1] if add.input[0] == mul.output[0] else add.input[0])
                if a is None or b is None: continue
                base = sg.input[0] + "_ccm_gate"
                recipes.append({"op": "gate", "out": base + "_add", "in": [sg.input[0]], "a": a, "b": b})
                for sub in users.get(add.output[0], []):
                    if sub.op_type == "Sub" and sub.input[1] == add.output[0]:
                        c = const(sub.input[0])
                        if c is not None:
                            recipes.append({"op": "gate_sub", "out": base + "_sub", "in": [base + "_add"], "c": c})

def convert(src, work):
    os.makedirs(work, exist_ok=True)
    m = onnx.load(src)
    fix_shapes(m)
    recipes = []
    gate_recipes(m, recipes)
    pf.consts_to_inits(m)
    nb = pf.fold_bn(m, recipes); ns = pf.fold_conv_scale(m, recipes)
    m, ok = onnxsim.simplify(m)
    if not ok: raise SystemExit("onnxsim")
    pf.consts_to_inits(m)
    nb += pf.fold_bn(m, recipes); ns += pf.fold_conv_scale(m, recipes)
    q = v.split_qkv(m); p = crd_recipes(m, recipes); gn = v.group_norm_4d(m)
    fixed = json.load(open(os.environ["CCM_SCALES"])) if os.environ.get("CCM_SCALES") else None
    sc = v.scale_norms(m, v.calib_input(SIDE), fixed=fixed)
    json.dump({n: k for n, _, k in sc}, open(os.path.join(work, "scales.json"), "w"))
    print("rewrites bn", nb, "scale", ns, "qkv", q, "dcr", p, "gn", gn, "norm", len(sc))
    pre = os.path.join(work, "pre.onnx"); onnx.save(m, pre)
    tf = os.path.join(work, "tf"); shutil.rmtree(tf, ignore_errors=True)
    subprocess.check_call([sys.executable, "-m", "onnx2tf", "-i", pre, "-o", tf, "-n"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    f = [x for x in os.listdir(tf) if x.endswith("_float32.tflite")][0]
    return os.path.join(tf, f), recipes

def apply_recipes(inits, recipes):
    """端末でもする計算（float32）"""
    env = dict(inits)
    for r in recipes:
        a = [env[x] for x in r["in"]]
        if r["op"] in ("bn_mul", "bn_add"):
            mul, add = pf.bn_mul_add(*[x.astype(np.float32) for x in a], r["eps"])
            c = mul.shape[0]
            env[r["out"]] = (mul if r["op"] == "bn_mul" else add).reshape(1, c, 1, 1)
        elif r["op"] == "scale_w":
            W, gam = a; co = W.shape[0]; env[r["out"]] = (W * gam.reshape(co).reshape(co, 1, 1, 1)).astype(np.float32)
        elif r["op"] == "scale_b":
            b, gam = a; env[r["out"]] = (b * gam.reshape(b.shape[0])).astype(np.float32)
        elif r["op"] == "gate":
            x = a[0].astype(np.float32).reshape(1)
            sgm = np.float32(1) / (np.float32(1) + np.exp(-x))
            env[r["out"]] = (sgm * np.float32(r["a"]) + np.float32(r["b"])).astype(np.float32)
        elif r["op"] == "gate_sub":
            env[r["out"]] = (np.float32(r["c"]) - a[0]).astype(np.float32)
        elif r["op"] == "dcr":
            A = a[0]; rr = r["r"]; c = A.shape[0] // (rr * rr)
            env[r["out"]] = A[np.array([cc * rr * rr + bb for bb in range(rr * rr) for cc in range(c)])]
        else:
            raise SystemExit("unknown recipe " + r["op"])
    return env

def tfl_buffers(data):
    m = S.Model.GetRootAsModel(data, 0); sg = m.Subgraphs(0); out = {}
    for t in range(sg.TensorsLength()):
        ten = sg.Tensors(t); b = ten.Buffer(); bb = m.Buffers(b)
        if bb.DataLength() == 0 or b in out: continue
        off = bb._tab.Vector(bb._tab.Offset(4))
        shape = [int(x) for x in ten.ShapeAsNumpy()] if ten.ShapeLength() else []
        out[b] = (ten.Type(), shape, off, bb.DataLength(), ten.Name().decode())
    return out

def find_layout(src, tshape, tdata):
    """src（ONNX の並び）をどう並べ替えると tflite の中身になるか: 軸の順（1 の軸は除く）"""
    s_dims = [d for d in src.shape if d != 1]; t_dims = [d for d in tshape if d != 1]
    if sorted(s_dims) != sorted(t_dims): return None
    a = src.reshape(s_dims) if s_dims else src.reshape(())
    for perm in itertools.permutations(range(len(s_dims))):
        if [s_dims[i] for i in perm] != t_dims: continue
        if np.array_equal(np.ascontiguousarray(np.transpose(a, perm)).ravel().view(np.uint32), tdata.view(np.uint32)):
            return list(perm)
    return None

def plan(tfl_path, env, names_from_user):
    data = open(tfl_path, "rb").read()
    bufs = tfl_buffers(data)
    by_sig = {}
    for k, a in env.items():
        if a.dtype != np.float32 or a.size == 0: continue
        by_sig.setdefault(hashlib.sha1(np.sort(a.ravel()).tobytes()).hexdigest(), []).append(k)
    holes = []; left = []
    for b, (ty, shape, off, n, name) in sorted(bufs.items(), key=lambda x: x[1][2]):
        if ty != 0: continue
        t = np.frombuffer(data[off:off + n], np.float32)
        cands = by_sig.get(hashlib.sha1(np.sort(t).tobytes()).hexdigest(), [])
        hit = None
        for c in sorted(cands, key=lambda c: (c not in names_from_user, c)):
            perm = find_layout(env[c], shape, t)
            if perm is not None: hit = (c, perm); break
        if hit is None and t.size == 1:
            for k, a in env.items():
                if k.endswith("_ccm_gate_add") or k.endswith("_ccm_gate_sub"):
                    if abs(float(a.ravel()[0]) - float(t[0])) <= 1e-6: hit = (k, []); break
        if hit: holes.append({"off": off, "len": n, "src": hit[0], "perm": hit[1], "shape": [d for d in env[hit[0]].shape if d != 1]})
        else: left.append((name, shape, n // 4))
    return data, holes, left

def write_template(path, data, holes, recipes, meta):
    parts = []; pos = 0
    for h in holes:
        parts.append(data[pos:h["off"]]); pos = h["off"] + h["len"]
    parts.append(data[pos:])
    skel = b"".join(parts)
    head = json.dumps({"meta": meta, "recipes": recipes, "holes": holes, "size": len(data)}, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(b"CCMV6TP1"); f.write(struct.pack("<I", len(head))); f.write(head); f.write(skel)

def inject(template, inits):
    raw = open(template, "rb").read(); assert raw[:8] == b"CCMV6TP1"
    hl = struct.unpack("<I", raw[8:12])[0]; head = json.loads(raw[12:12 + hl]); skel = raw[12 + hl:]
    env = apply_recipes(inits, head["recipes"])
    out = bytearray(); sp = 0; pos = 0
    for h in head["holes"]:
        k = h["off"] - pos; out += skel[sp:sp + k]; sp += k; pos += k
        a = env[h["src"]].reshape(h["shape"]) if h["shape"] else env[h["src"]].reshape(())
        out += np.ascontiguousarray(np.transpose(a, h["perm"])).astype(np.float32).tobytes(); pos += h["len"]
    out += skel[sp:]
    assert len(out) == head["size"]
    return bytes(out)

def load_inits(path):
    m = onnx.load(path)
    return {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}

if __name__ == "__main__":
    src, work, tfl_out, tpl_out = sys.argv[1:5]
    tfl, recipes = convert(src, work)
    shutil.copyfile(tfl, tfl_out)
    inits = load_inits(src)
    env = apply_recipes(inits, recipes)
    data, holes, left = plan(tfl_out, env, set(inits))
    print("holes", len(holes), "bytes", sum(h["len"] for h in holes), "left floats", sum(x[2] for x in left), "left tensors", len(left))
    for l in left[:30]: print("  left", l)
    write_template(tpl_out, data, holes, recipes, {"side": SIDE})
    print("template", os.path.getsize(tpl_out))
    again = inject(tpl_out, inits)
    print("inject identical", again == data)
