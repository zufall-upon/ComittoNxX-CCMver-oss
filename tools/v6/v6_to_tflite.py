# Manga Light Colorizer V6（v6_generator.onnx）を、ComittoNxX-CCMver の GPU（LiteRT）用 .tfl に変換する。
# 自分で入手した V6 を自分の端末で使うためのもの（変換したファイルを配らないこと）。
#
# アプリと同じ使い方に合わせて形を固定する: 入力 512x512 の灰色1枚、SAM（sam_level0/1）と WD14 は 0。
# GPU 用に書き換える（答えは変わらない）: 5次元の注意機構を4次元に、PixelShuffle を並べ替え、GroupNorm を4次元に、
# FP16 であふれる正規化の入力を 2 のべきで縮める（縮め方は作り物の白黒画像で測る）。
# 使い方:  python v6_to_tflite.py v6_generator.onnx [出力.tfl]
#   要るもの: Python 3.11〜3.13、pip install onnx onnxruntime onnxsim "tensorflow==2.20.*" tf_keras onnx2tf onnx_graphsurgeon sng4onnx psutil
# できた .tfl（既定 v6_generator-gpu.tfl）を、端末の V6 の .onnx と同じフォルダに置く。
import os, shutil, subprocess, sys, tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper

SIDE = 512


def fix_inputs(src, dst):
    m = onnx.load(src)
    g = m.graph
    keep = []
    for i in list(g.input):
        if i.name == "L_bw":
            dims = i.type.tensor_type.shape.dim
            for d, v in zip(dims, [1, 1, SIDE, SIDE]):
                d.ClearField("dim_param")
                d.dim_value = v
            keep.append(i)
            continue
        shape = {"sam_level0": [1, 256, SIDE // 16, SIDE // 16], "sam_level1": [1, 256, SIDE // 32, SIDE // 32], "wd14_embedding": [1, 1024]}.get(i.name)
        if shape is None:
            raise SystemExit(f"V6 ではないモデルのようです（入力 {i.name}）")
        g.initializer.append(numpy_helper.from_array(np.zeros(shape, np.float32), i.name))
    del g.input[:]
    g.input.extend(keep)
    for o in g.output:
        for d, v in zip(o.type.tensor_type.shape.dim, [1, 3, SIDE, SIDE]):
            d.ClearField("dim_param")
            d.dim_value = v
    onnx.save(m, dst)


def _init(g, name):
    for i in g.initializer:
        if i.name == name: return i
    return None

def split_qkv(m):
    """注意機構の qkv: Reshape(5次元)→Transpose→Split→Squeeze を、Split(3分割)→Reshape(4次元)→Transpose に置き換える"""
    g = m.graph
    by_out = {o: n for n in g.node for o in n.output}
    users = {}
    for n in g.node:
        for i in n.input: users.setdefault(i, []).append(n)
    drop, add, done = set(), [], 0
    for sp in [n for n in g.node if n.op_type == "Split"]:
        tr = by_out.get(sp.input[0])
        if tr is None or tr.op_type != "Transpose": continue
        perm = list(helper.get_attribute_value(next(a for a in tr.attribute if a.name == "perm")))
        rs = by_out.get(tr.input[0])
        if perm != [2, 0, 3, 1, 4] or rs is None or rs.op_type != "Reshape": continue
        shp = _init(g, rs.input[1])
        if shp is None: continue
        b, n_tok, three, heads, dim = [int(x) for x in numpy_helper.to_array(shp)]
        if three != 3: continue
        sq = [users[o][0] for o in sp.output]
        if any(len(users.get(o, [])) != 1 or u.op_type != "Squeeze" for o, u in zip(sp.output, sq)): continue
        pre = rs.name + "_ccm"
        sizes = pre + "_sizes"; shape4 = pre + "_shape4"
        g.initializer.append(numpy_helper.from_array(np.array([heads * dim] * 3, np.int64), sizes))
        g.initializer.append(numpy_helper.from_array(np.array([b, n_tok, heads, dim], np.int64), shape4))
        parts = [f"{pre}_p{k}" for k in range(3)]
        add.append(helper.make_node("Split", [rs.input[0], sizes], parts, name=pre + "_split", axis=-1))
        for k in range(3):
            r4 = f"{pre}_r{k}"
            add.append(helper.make_node("Reshape", [parts[k], shape4], [r4], name=pre + f"_reshape{k}"))
            add.append(helper.make_node("Transpose", [r4], [sq[k].output[0]], name=pre + f"_tr{k}", perm=[0, 2, 1, 3]))
        drop.update(id(x) for x in [rs, tr, sp] + sq)
        done += 1
    keep = [n for n in g.node if id(n) not in drop]
    # 置き換えた部品を元の位置に入れるため、先頭からの順をつけ直す
    del g.node[:]
    g.node.extend(_topo(keep + add, g))
    return done

def _topo(nodes, g):
    have = {i.name for i in g.input} | {i.name for i in g.initializer} | {""}
    out, rest = [], list(nodes)
    while rest:
        nxt = []
        for n in rest:
            if all(i in have for i in n.input):
                out.append(n); have.update(n.output)
            else:
                nxt.append(n)
        if len(nxt) == len(rest): raise SystemExit("グラフの並べ直しに失敗")
        rest = nxt
    return out

def crd_to_dcr(m):
    """PixelShuffle（DepthToSpace CRD）を、前の Conv の出力チャンネルを並べ替えて DCR にする（GATHER を出さないため）"""
    g = m.graph
    by_out = {o: n for n in g.node for o in n.output}
    users = {}
    for n in g.node:
        for i in n.input: users.setdefault(i, []).append(n)
    done = 0
    for d in [n for n in g.node if n.op_type == "DepthToSpace"]:
        mode = next((a for a in d.attribute if a.name == "mode"), None)
        if mode is None or helper.get_attribute_value(mode) != b"CRD": continue
        conv = by_out.get(d.input[0])
        if conv is None or conv.op_type != "Conv" or len(users[d.input[0]]) != 1: continue
        r = helper.get_attribute_value(next(a for a in d.attribute if a.name == "blocksize"))
        w = _init(g, conv.input[1]); bias = _init(g, conv.input[2]) if len(conv.input) > 2 else None
        if w is None or len(users[conv.input[1]]) != 1 or (bias is not None and len(users[conv.input[2]]) != 1): continue
        W = numpy_helper.to_array(w); co = W.shape[0]; c = co // (r * r)
        idx = np.array([cc * r * r + bb for bb in range(r * r) for cc in range(c)])
        w.CopyFrom(numpy_helper.from_array(W[idx], w.name))
        if bias is not None:
            B = numpy_helper.to_array(bias); bias.CopyFrom(numpy_helper.from_array(B[idx], bias.name))
        mode.s = b"DCR"
        done += 1
    return done

def group_norm_4d(m):
    """GroupNorm（Reshape で [1,G,N] → InstanceNorm）を [1,G,C/G*H,W] の4次元にする。GPU は巨大な1次元を苦手とするため（答えは同じ）"""
    from onnx import shape_inference
    g = m.graph
    inferred = shape_inference.infer_shapes(m)
    dims = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(inferred.graph.value_info) + list(inferred.graph.input)}
    by_out = {o: n for n in g.node for o in n.output}
    users = {}
    for n in g.node:
        for i in n.input: users.setdefault(i, []).append(n)
    done = 0
    for n in [x for x in g.node if x.op_type == "InstanceNormalization"]:
        rs = by_out.get(n.input[0])
        if rs is None or rs.op_type != "Reshape" or len(users[rs.output[0]]) != 1: continue
        src = dims.get(rs.input[0]); mid = dims.get(rs.output[0])
        if not src or not mid or len(src) != 4 or len(mid) != 3 or 0 in src: continue
        b, c, h, w = src; grp = mid[1]
        if b != 1 or c % grp: continue
        name = rs.name + "_ccm_4d"
        g.initializer.append(numpy_helper.from_array(np.array([1, grp, (c // grp) * h, w], np.int64), name))
        rs.input[1] = name
        done += 1
    return done


def calib_input(side=512):
    """答え合わせ用の作り物の白黒画像（線・べた・網点・グラデーション）。手持ちの画像は使わない"""
    y, x = np.mgrid[0:side, 0:side].astype(np.float32) / side
    img = 0.85 + 0.1 * np.sin(x * 9) * np.cos(y * 7)
    rng = np.random.RandomState(7)
    for _ in range(60):
        cx, cy, r = rng.rand(3) * [side, side, side / 6]
        d = np.abs(np.hypot(np.mgrid[0:side, 0:side][1] - cx, np.mgrid[0:side, 0:side][0] - cy) - r)
        img = np.where(d < 1.5, 0.05, img)
    img[side // 2:, : side // 3] = 0.1
    dots = ((np.mgrid[0:side, 0:side][0] % 6 < 3) & (np.mgrid[0:side, 0:side][1] % 6 < 3))
    img[: side // 3, side // 2:] = np.where(dots[: side // 3, side // 2:], 0.3, 0.9)
    return np.clip(img, 0, 1)[None, None] * 2 - 1

def scale_norms(m, x, limit=64.0, target=32.0, fixed=None):
    """FP16 の GPU で分散の2乗があふれないよう、値の大きい InstanceNorm の入力を 2 のべきで縮める（eps も合わせるので計算は同じ）"""
    import onnxruntime as ort
    g = m.graph
    norms = [n for n in g.node if n.op_type == "InstanceNormalization"]
    if fixed is not None:
        vals = None
    else:
      probe = onnx.ModelProto(); probe.CopyFrom(m)
      have = {o.name for o in probe.graph.output}
      for n in norms:
          if n.input[0] not in have:
              probe.graph.output.append(helper.make_tensor_value_info(n.input[0], onnx.TensorProto.FLOAT, None)); have.add(n.input[0])
      so = ort.SessionOptions(); so.log_severity_level = 3
      s = ort.InferenceSession(probe.SerializeToString(), so, providers=["CPUExecutionProvider"])
      names = [o.name for o in probe.graph.output]
      feeds = {g.input[0].name: x}
      for i in g.input[1:]:
          feeds[i.name] = np.zeros([d.dim_value for d in i.type.tensor_type.shape.dim], np.float32)
      vals = dict(zip(names, s.run(None, feeds)))
    done = []
    for n in norms:
        if fixed is not None:
            if n.name not in fixed: continue
            peak, k = 0.0, fixed[n.name]
        else:
            peak = float(np.abs(vals[n.input[0]]).max())
            if peak <= limit: continue
            k = 2.0 ** -int(np.ceil(np.log2(peak / target)))
        kname = n.name + "_ccm_k"
        g.initializer.append(numpy_helper.from_array(np.array(k, np.float32), kname))
        scaled = n.name + "_ccm_in"
        g.node.insert(list(g.node).index(n), helper.make_node("Mul", [n.input[0], kname], [scaled], name=n.name + "_ccm_scale"))
        n.input[0] = scaled
        eps = next((a for a in n.attribute if a.name == "epsilon"), None)
        if eps is None:
            n.attribute.append(helper.make_attribute("epsilon", 1e-5 * k * k))
        else:
            eps.f = eps.f * k * k
        done.append((n.name, peak, k))
    return done


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__ or "python v6_to_tflite.py v6_generator.onnx [out.tfl]")
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + "-gpu.tfl"
    work = tempfile.mkdtemp(prefix="v6tfl-")
    try:
        fixed = os.path.join(work, "v6_fixed.onnx")
        fix_inputs(src, fixed)
        import onnxsim
        m, ok = onnxsim.simplify(onnx.load(fixed))
        if not ok:
            raise SystemExit("onnxsim で整理できませんでした")
        q = split_qkv(m)
        p = crd_to_dcr(m)
        gn = group_norm_4d(m)
        s = scale_norms(m, calib_input(SIDE))
        if q == 0:
            raise SystemExit("注意機構の形が想定と違います（V6 の別版かもしれません）")
        print(f"GPU 用に書き換え: 注意機構 {q} 箇所、PixelShuffle {p} 箇所、GroupNorm {gn} 箇所、正規化の縮め {len(s)} 箇所")
        simp = os.path.join(work, "v6_512.onnx")
        onnx.save(m, simp)
        tf_dir = os.path.join(work, "tf")
        subprocess.check_call([sys.executable, "-m", "onnx2tf", "-i", simp, "-o", tf_dir, "-n"])
        # FP32 の版を使う（onnx2tf の float16 版は計算まで FP16 で、CPU で答え合わせできない。GPU は FP16 で計算する）
        made = [f for f in os.listdir(tf_dir) if f.endswith("_float32.tflite")]
        if not made:
            raise SystemExit("tflite ができませんでした")
        shutil.copyfile(os.path.join(tf_dir, made[0]), out)
        print("できました:", out, os.path.getsize(out), "バイト")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
