# rec_dpu.py <lpr_rec.onnx, simplified> <out.onnx>: the plate recognizer
# rewritten into what the XM530V200's accelerator and tools/xmdpu compute,
# with the same arithmetic, checked against the original in FP32 at the end.
#
# The accelerator's kernels and strides are square (tools/xmdpu: anything
# else hung it or left it computing wrong), and a layer takes at most 768
# channels in or out (1344 came out wrong, measured). So:
#
# 0. Half of it. lpr_rec cuts its 64-row input into a top and a bottom
#    32-row half, runs the same weights over each and joins the two side by
#    side; a 1x1 projection after the join is per column, so it can come
#    before. The network is one half, run on each by the caller, which joins
#    the outputs: the same arithmetic. (OpenIPC/xmnpu-models' rec_xm.py does
#    this too.)
# 1. A depthwise convolution at stride (2, 1) runs at stride 1, and a slice
#    keeps its even rows, after the ReLU that follows it (ReLU works value by
#    value): row r at stride 2 is row 2r at stride 1.
# 2. The 4x1 average stays an AveragePool: tools/xmdpu runs it on the CPU.
# 3. A 1x13 convolution, C channels in: its input padded with six zero
#    columns either side, and thirteen slices of that, each the input moved
#    -6..6 columns; then 1x1 convolutions over those copies side by side,
#    each over as many as 768 channels hold (four of 192, three of 256),
#    their outputs added, and the ReLU after it on an identity 1x1
#    convolution, since the accelerator applies none to an add (a
#    depthwise one would take 256 groups, and a layer holds 255). The bias
#    goes with the first group.
import sys

import numpy as np
import onnx
import onnx.utils
from onnx import helper, numpy_helper as nh, shape_inference

MAX_C = 768

src, dst = sys.argv[1], sys.argv[2]
whole = onnx.load(src)
wg = whole.graph
cat = next(n for n in wg.node if n.output[0] == "feat")
proj0 = next(n for n in wg.node if n.output[0] == "proj")
top = next(n for n in wg.node if n.op_type == "Slice")
half = onnx.utils.Extractor(whole).extract_model([top.output[0]], [cat.input[0]])
h0 = half.graph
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


old_in, last = h0.input[0].name, cat.input[0]
rename = {old_in: "image"}
users = {}
for n in h0.node:
    for i in n.input:
        users.setdefault(i, []).append(n)


def name_of(t):
    return rename.get(t, t)


for n in h0.node:
    ins = [name_of(i) for i in n.input]
    k = attr(n, "kernel_shape")
    st = attr(n, "strides", [1, 1])
    if n.op_type == "Conv" and st == [2, 1]:
        # 1. stride 1, then the ReLU, then the even rows
        relu = users[n.output[0]][0]
        assert relu.op_type == "Relu" and len(users[n.output[0]]) == 1
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        a["strides"] = [1, 1]
        nodes.append(helper.make_node("Conv", ins, [n.output[0]], name=n.name, **a))
        nodes.append(helper.make_node("Relu", [n.output[0]], [relu.output[0] + "_s1"],
                                      name=relu.name))
        nodes.append(helper.make_node(
            "Slice", [relu.output[0] + "_s1", const(n.name + "_s", [0]),
                      const(n.name + "_e", [1 << 30]), const(n.name + "_a", [2]),
                      const(n.name + "_p", [2])], [relu.output[0]], name=n.name + "_rows"))
        relu.op_type = "Done"
    elif n.op_type == "Conv" and k == [1, 13]:
        # 3. thirteen moved copies, 1x1 convolutions over them, added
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
                "Slice", [p, const(c + "s", [j]), const(c + "e", [j + 128]),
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
        nodes.append(helper.make_node("Relu", [idw], [relu.output[0]], name=relu.name))
        relu.op_type = "Done"
    elif n.op_type != "Done":
        nodes.append(helper.make_node(n.op_type, ins, list(n.output), name=n.name,
                                      **{a.name: helper.get_attribute_value(a)
                                         for a in n.attribute}))
# 0. the projection, per column, on this half
nodes.append(helper.make_node("Identity", [last], ["feat"], name="feat"))
nodes.append(helper.make_node("Conv", ["feat"] + list(proj0.input[1:]), ["proj"], name="proj",
                              **{a.name: helper.get_attribute_value(a) for a in proj0.attribute}))
used = {i for n in nodes for i in n.input}
keep = [i for i in h0.initializer if i.name in used]
keep += [i for i in wg.initializer if i.name in proj0.input[1:]]
graph = helper.make_graph(
    nodes, "lpr_rec_dpu",
    [helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1, 3, 32, 128])],
    [helper.make_tensor_value_info("feat", onnx.TensorProto.FLOAT, [1, 256, 1, 128]),
     helper.make_tensor_value_info("proj", onnx.TensorProto.FLOAT, [1, 128, 1, 128])],
    keep + new_inits)
m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
m.ir_version = 7
# no Identity for tools/xmdpu: the last ReLU is feat itself
for nd in m.graph.node:
    if nd.op_type == "Identity":
        src_t = nd.input[0]
        for x in m.graph.node:
            x.output[:] = ["feat" if o == src_t else o for o in x.output]
            x.input[:] = ["feat" if i == src_t else i for i in x.input]
m.graph.node.remove(next(nd for nd in m.graph.node if nd.op_type == "Identity"))
m = shape_inference.infer_shapes(m)
onnx.checker.check_model(m)
onnx.save(m, dst)

# The same arithmetic: each half through the rewrite, joined, against the
# original on random pictures.
import onnxruntime as ort  # noqa: E402

a = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
r = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
rng = np.random.default_rng(0)
worst = 0.0
for _ in range(4):
    x = rng.uniform(-1, 1, (1, 3, 64, 128)).astype(np.float32)
    feat, proj = a.run(["feat", "proj"], {a.get_inputs()[0].name: x})
    halves = [r.run(["feat", "proj"], {"image": x[:, :, 32 * i:32 * (i + 1)]}) for i in (0, 1)]
    for want, got in ((feat, np.concatenate([h[0] for h in halves], 3)),
                      (proj, np.concatenate([h[1] for h in halves], 3))):
        worst = max(worst, float(np.abs(want - got).max() / (np.abs(want).max() + 1e-9)))
print("%s: %d nodes; against the original, largest difference %.2e of the range"
      % (dst, len(m.graph.node), worst))
if worst > 1e-4:
    sys.exit("the rewrite does not compute what the original does")
