# sim_dets.py <xmdpu-dir> <model>.dpu <images-dir> <out> [<shard> <shards>]
#
# The int8 model's detections on every <images-dir>/*.jpg, as the camera
# gets them: "<image id> x1 y1 x2 y2 score class" in input pixels, every
# class at or above 0.001 in each cell, per-class NMS at IoU 0.7, at most
# 300 per image -- what operating_points.py scores (the same format as
# OpenIPC/xmnpu-models' sim_dets.py).
#
# The model runs in tools/xmdpu's simulator (OpenIPC/openxiongmai), which
# is bit-exact with the XM530V200's accelerator, on the picture stretched
# to the input, as three u8 planes B, G and R, the way majestic hands it
# over. <shard> of <shards> takes every <shards>-th picture, for running
# several at once.
import glob
import os
import sys

import numpy as np

CONF, NMS_IOU, MAX_DET, BINS = 0.001, 0.7, 300, 16


def iou(a, b):
    w = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    h = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - i)


def decode(outs, h):
    """Every (cell, class) at or above CONF, DFL boxes, NMS as on the camera."""
    boxes, scores, classes = [], [], []
    logit_min = np.log(CONF / (1 - CONF))
    for box, cls in zip(outs[0::2], outs[1::2]):
        nc, gh, gw = cls.shape
        stride = h / gh
        c_idx, cell = np.nonzero(cls.reshape(nc, -1) >= logit_min)
        if not len(cell):
            continue
        d = box.reshape(4, BINS, -1)[:, :, cell]
        d = np.exp(d - d.max(1, keepdims=True))
        dist = (d / d.sum(1, keepdims=True) * np.arange(BINS)[None, :, None]).sum(1) * stride
        cx, cy = (cell % gw + 0.5) * stride, (cell // gw + 0.5) * stride
        boxes.append(np.stack([cx - dist[0], cy - dist[1], cx + dist[2], cy + dist[3]], 1))
        scores.append(1 / (1 + np.exp(-cls.reshape(nc, -1)[c_idx, cell])))
        classes.append(c_idx)
    if not boxes:
        return []
    b, s, c = np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes)
    order = np.argsort(-s, kind="stable")
    b, s, c = b[order], s[order], c[order]
    keep = []
    for i in range(len(s)):
        if len(keep) == MAX_DET:
            break
        k = np.array(keep, int)
        same = k[c[k] == c[i]] if len(k) else k
        if len(same) and (iou(b[i], b[same]) > NMS_IOU).any():
            continue
        keep.append(i)
    return [(*b[i], s[i], c[i]) for i in keep]


def main(xmdpu, dpu, src, out, shard=0, shards=1):
    sys.path.insert(0, xmdpu)
    import sim
    import xmv1
    from PIL import Image

    shard, shards = int(shard), int(shards)
    m = xmv1.read(open(dpu, "rb").read())
    _, _, h, w = m.inputs[0][1].dims
    files = sorted(glob.glob(f"{src}/*.jpg"))[shard::shards]
    with open(out, "w") as o:
        for n, f in enumerate(files):
            im = Image.open(f).convert("RGB").resize((w, h), Image.BILINEAR)
            planes = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)[[2, 1, 0]]
            q = sim.run_model(m, np.ascontiguousarray(planes))
            outs = [qi.astype(np.float32) * 2.0 ** -t.quant.fl for qi, (_, t) in zip(q, m.outputs)]
            iid = os.path.basename(f)[:-4]
            for x1, y1, x2, y2, s, c in decode(outs, h):
                o.write(f"{iid} {x1:.1f} {y1:.1f} {x2:.1f} {y2:.1f} {s:.4f} {c}\n")
            if n % 250 == 0:
                print(f"{out}: {n}/{len(files)}", flush=True)
        # How many pictures this covered, which one with no detections at
        # all does not otherwise say: the publish job adds these up.
        o.write(f"# frames {len(files)}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
