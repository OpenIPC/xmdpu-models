# rec_dpu.py <lpr_rec.onnx, simplified> <out.onnx>: the plate recognizer
# rewritten into what the XM530V200's accelerator and tools/xmdpu compute,
# whole, with the same arithmetic, checked against the original in FP32 at
# the end.
#
# lpr_rec reads its 64-row crop as streams of 128 columns: the top and the
# bottom 32-row half through the same layers, and for a model that reads
# the whole plate too (lpr-world-v2), the crop averaged two rows into one
# through layers of its own. It joins them side by side, and a 1x1
# projection (proj) follows. The accelerator's kernels and strides are
# square (tools/xmdpu: anything else hung it or left it computing wrong),
# and a layer takes at most 768 channels in or out (1344 came out wrong,
# measured). So:
#
# 0. The streams are not joined: each is two outputs, feat<k> and proj<k>,
#    in the order the original joins them, and the camera joins them; the
#    projection is per column, so proj<k> is it on stream k alone. Each
#    output keeps its own fixed point. The network runs once a plate.
# 1. The input goes to an identity 1x1 convolution first: the compiler
#    folds 1/std into the convolutions that read the input, and the slices
#    of rows and the two-row average are CPU layers. With the input at
#    pixel - 128 and its output at fixed point 7 it is exact.
# 2. The slices of rows and the two-row average stay Slice and AveragePool:
#    tools/xmdpu runs them on the CPU, as it does the 4x1 average.
# 3. A depthwise convolution at stride (2, 1) runs at stride 1, and a slice
#    keeps its even rows, after the ReLU that follows it (ReLU works value by
#    value): row r at stride 2 is row 2r at stride 1.
# 4. A 1x13 convolution, C channels in: its input padded with six zero
#    columns either side, and thirteen slices of that, each the input moved
#    -6..6 columns; then 1x1 convolutions over those copies side by side,
#    each over as many as 768 channels hold (four of 192, three of 256),
#    their outputs added, and the ReLU after it on an identity 1x1
#    convolution, since the accelerator applies none to an add (a
#    depthwise one would take 256 groups, and a layer holds 255). The bias
#    goes with the first group. That ReLU is the stream's feat<k>.
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper as nh, shape_inference

MAX_C = 768

src, dst = sys.argv[1], sys.argv[2]
whole = onnx.load(src)
wg = whole.graph
cat = next(n for n in wg.node if n.output[0] == "feat")
assert cat.op_type == "Concat" and helper.get_attribute_value(cat.attribute[0]) == 3, \
    "the streams are joined along the width"
proj0 = next(n for n in wg.node if n.op_type == "Conv" and n.input[0] == "feat")
streams = list(cat.input)
image = wg.input[0].name
_, C_IN, H, W = (d.dim_value for d in wg.input[0].type.tensor_type.shape.dim)
inits = {i.name: nh.to_array(i) for i in wg.initializer}
nodes, new_inits = [], []


def attr(n, name, default=None):
    for a in n.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def const(name, v, dtype=np.int64):
    new_inits.append(nh.from_array(np.asarray(v, dtype), name))
    return name


users = {}
for n in wg.node:
    for i in n.input:
        users.setdefault(i, []).append(n)

# 1. the input through an identity convolution, which everything reads
x = image + "_n"
nodes.append(helper.make_node(
    "Conv", [image, const(x + "w", np.eye(C_IN)[:, :, None, None], np.float32),
             const(x + "b", np.zeros(C_IN), np.float32)], [x], name=x, kernel_shape=[1, 1]))
rename = {image: x}
for k, s in enumerate(streams):
    rename[s] = "feat%d" % k


def name_of(t):
    return rename.get(t, t)


for n in wg.node:
    if n is cat or n is proj0:
        continue
    ins = [name_of(i) for i in n.input]
    outs = [name_of(o) for o in n.output]
    k = attr(n, "kernel_shape")
    st = attr(n, "strides", [1, 1])
    if n.op_type == "AveragePool" and n.input[0] == image:
        # 2. the whole plate's two-row average, on the CPU
        assert k == [2, 1] and st == [2, 1] and not any(attr(n, "pads", [0] * 4)), (k, st)
        nodes.append(helper.make_node("AveragePool", ins, outs, name=n.name,
                                      kernel_shape=k, strides=st))
    elif n.op_type == "Conv" and st == [2, 1]:
        # 3. stride 1, then the ReLU, then the even rows
        relu = users[n.output[0]][0]
        assert relu.op_type == "Relu" and len(users[n.output[0]]) == 1
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        a["strides"] = [1, 1]
        nodes.append(helper.make_node("Conv", ins, outs, name=n.name, **a))
        r = name_of(relu.output[0])
        nodes.append(helper.make_node("Relu", outs, [r + "_s1"], name=relu.name))
        nodes.append(helper.make_node(
            "Slice", [r + "_s1", const(n.name + "_s", [0]), const(n.name + "_e", [1 << 30]),
                      const(n.name + "_a", [2]), const(n.name + "_p", [2])], [r],
            name=n.name + "_rows"))
        relu.op_type = "Done"
    elif n.op_type == "Conv" and k == [1, 13]:
        # 4. thirteen moved copies, 1x1 convolutions over them, added
        relu = users[n.output[0]][0]
        assert relu.op_type == "Relu" and len(users[n.output[0]]) == 1
        w, b = inits[n.input[1]], inits[n.input[2]]
        cout, cin, _, taps = w.shape
        side = taps // 2
        p = n.name + "_pad"
        nodes.append(helper.make_node(
            "Pad", [ins[0], const(p + "s", [0, 0, 0, side, 0, 0, 0, side])], [p],
            name=p, mode="constant"))
        copies = []
        for j in range(taps):
            c = "%s_m%d" % (n.name, j)
            nodes.append(helper.make_node(
                "Slice", [p, const(c + "s", [j]), const(c + "e", [j + W]),
                          const(c + "a", [3])], [c], name=c))
            copies.append(c)
        per = MAX_C // cin
        parts = []
        for g0 in range(0, taps, per):
            js = list(range(g0, min(g0 + per, taps)))
            grp = "%s_g%d" % (n.name, g0)
            if len(js) > 1:
                nodes.append(helper.make_node("Concat", [copies[j] for j in js], [grp],
                                              name=grp, axis=1))
            else:
                grp = copies[js[0]]
            wk = np.concatenate([w[:, :, 0, j] for j in js], axis=1)[:, :, None, None]
            bk = b if g0 == 0 else np.zeros_like(b)
            out = "%s_p%d" % (n.name, g0)
            nodes.append(helper.make_node(
                "Conv", [grp, const(out + "w", wk, np.float32), const(out + "b", bk, np.float32)],
                [out], name=out, kernel_shape=[1, 1]))
            parts.append(out)
        s = parts[0]
        for i, q in enumerate(parts[1:]):
            t = "%s_sum%d" % (n.name, i)
            nodes.append(helper.make_node("Add", [s, q], [t], name=t))
            s = t
        idw = n.name + "_id"
        nodes.append(helper.make_node(
            "Conv", [s, const(idw + "w", np.eye(cout)[:, :, None, None], np.float32),
                     const(idw + "b", np.zeros(cout), np.float32)],
            [idw], name=idw, kernel_shape=[1, 1]))
        nodes.append(helper.make_node("Relu", [idw], [name_of(relu.output[0])], name=relu.name))
        relu.op_type = "Done"
    elif n.op_type != "Done":
        nodes.append(helper.make_node(n.op_type, ins, outs, name=n.name,
                                      **{a.name: helper.get_attribute_value(a)
                                         for a in n.attribute}))
# 0. the projection, per column, on each stream
pa = {a.name: helper.get_attribute_value(a) for a in proj0.attribute}
P, F = inits[proj0.input[1]].shape[:2]
outputs = []
for k in range(len(streams)):
    nodes.append(helper.make_node("Conv", ["feat%d" % k] + list(proj0.input[1:]), ["proj%d" % k],
                                  name="proj%d" % k, **pa))
    outputs += [helper.make_tensor_value_info("feat%d" % k, onnx.TensorProto.FLOAT, [1, F, 1, W]),
                helper.make_tensor_value_info("proj%d" % k, onnx.TensorProto.FLOAT, [1, P, 1, W])]
used = {i for n in nodes for i in n.input}
keep = [i for i in wg.initializer if i.name in used]
graph = helper.make_graph(
    nodes, "lpr_rec_dpu",
    [helper.make_tensor_value_info(image, onnx.TensorProto.FLOAT, [1, C_IN, H, W])],
    outputs, keep + new_inits)
m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
m.ir_version = 7
m = shape_inference.infer_shapes(m)
onnx.checker.check_model(m)
onnx.save(m, dst)

# The same arithmetic: the streams joined, against the original on random
# pictures.
import onnxruntime as ort  # noqa: E402

a = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
r = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
rng = np.random.default_rng(0)
worst = 0.0
for _ in range(4):
    x = rng.uniform(-1, 1, (1, C_IN, H, W)).astype(np.float32)
    feat, proj = a.run(["feat", "proj"], {image: x})
    got = r.run(None, {image: x})
    for want, parts in ((feat, got[0::2]), (proj, got[1::2])):
        joined = np.concatenate(parts, 3)
        assert joined.shape == want.shape, (joined.shape, want.shape)
        worst = max(worst, float(np.abs(want - joined).max() / (np.abs(want).max() + 1e-12)))
print("%s: %d streams, %d nodes; joined, against the original, largest difference %.2e "
      "of the range" % (dst, len(streams), len(m.graph.node), worst))
if worst > 1e-5:
    sys.exit("the rewrite does not compute what the original does")
