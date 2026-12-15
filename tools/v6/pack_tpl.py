# 雛形(JSON版) → 端末用の CCMV6TP2
import sys, json, struct, onnx
KIND = {"bn_mul": 1, "bn_add": 2, "scale_w": 3, "scale_b": 4, "dcr": 5, "gate": 6, "gate_sub": 7}
def main(tpl, src_onnx, out):
    raw = open(tpl, "rb").read(); assert raw[:8] == b"CCMV6TP1"
    hl = struct.unpack("<I", raw[8:12])[0]; head = json.loads(raw[12:12 + hl]); skel = raw[12 + hl:]
    m = onnx.load(src_onnx, load_external_data=False)
    dims = {i.name: list(i.dims) for i in m.graph.initializer if i.data_type == 1}
    outs = {r["out"] for r in head["recipes"]}
    ids, vals = {}, []
    def need(name):
        if name in ids: return ids[name]
        if name in outs: raise SystemExit("order " + name)
        if name not in dims: raise SystemExit("端末で作れない値: " + name)
        ids[name] = len(vals); vals.append(b"\0" + struct.pack("<H", len(name.encode())) + name.encode() + struct.pack("<B", len(dims[name])) + b"".join(struct.pack("<I", d) for d in dims[name]))
        return ids[name]
    for r in head["recipes"]:
        ins = [need(x) for x in r["in"]]
        p0 = r.get("eps", r.get("a", r.get("c", 0.0))); p1 = r.get("b", 0.0)
        ids[r["out"]] = len(vals)
        vals.append(struct.pack("<BB", KIND[r["op"]], len(ins)) + b"".join(struct.pack("<I", i) for i in ins) + struct.pack("<ffI", p0, p1, r.get("r", 0)))
    for h in head["holes"]: need(h["src"]) if h["src"] not in ids else None
    hs = []
    for h in head["holes"]:
        nd = len(h["shape"])
        hs.append(struct.pack("<QQIB", h["off"], h["len"], ids[h["src"]], nd) + b"".join(struct.pack("<I", d) for d in h["shape"]) + bytes(h["perm"]))
    with open(out, "wb") as f:
        f.write(b"CCMV6TP2" + struct.pack("<IQ", 1, head["size"]))
        f.write(struct.pack("<I", len(vals))); f.write(b"".join(vals))
        f.write(struct.pack("<I", len(hs))); f.write(b"".join(hs))
        f.write(struct.pack("<Q", len(skel))); f.write(skel)
    print("packed", len(vals), "values", len(hs), "holes", len(skel), "skeleton")
if __name__ == "__main__": main(*sys.argv[1:4])
