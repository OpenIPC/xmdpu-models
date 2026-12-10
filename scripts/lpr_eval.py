# lpr_eval.py <xmdpu-dir> <out>: the int8 plate pipeline against FP32 on
# the eval set; writes <out>/lpr_eval.md, non-zero on a failure.
#
# The int8 side is the compiled .dpu files in tools/xmdpu's simulator,
# which the XM530V200 computes bit for bit, through the steps the camera
# takes: the spotter on the window's B, G, R planes, the STN on the crop's
# Y, U, V planes with its head in float (lpr_stn_head.bin), the recognizer
# once on the rectified crop, its streams joined, the decoder in float. The FP32 side is the original networks in onnxruntime on the
# same pixels.
#
# The gate is OpenIPC/xmnpu-models' (its lpr_eval.py, which explains each
# number), on synthetic plates the FP32 models were never trained on: the
# spotter finds the plate where it was pasted (IoU >= 0.5) on at least FIND
# of them in FP32, and int8 finds it on at least PASS of those (and on
# CAMERA_PASS of those FP32 finds at the camera's own score); int8 reads the
# same text on at least READ of the ones FP32 reads right; and the
# recognizer's features keep a mean cosine similarity of at least COS.
import glob
import os
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lpr  # noqa: E402

FIND, PASS, READ, COS = 0.60, 0.92, 0.90, 0.98
CAMERA_PASS, READ_FP = 0.85, 0.25
CAMERA_SCORE = 0.40  # the score majestic reads a plate from
SPOT_SCORE = 0.10  # synthetic plates score lower in FP32 too
xmdpu, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, xmdpu)
import sim  # noqa: E402
import xmv1  # noqa: E402

ev = f"{out}/lpr/eval"
G = lpr.tps_matrix()
sess = lambda n: ort.InferenceSession(f"{out}/onnx/{n}.onnx", providers=["CPUExecutionProvider"])  # noqa: E731
norm = lambda u8: ((u8.astype(np.float32) - 128) / 128).transpose(2, 0, 1)[None]  # noqa: E731
ids = [os.path.basename(p)[:-4] for p in sorted(glob.glob(f"{ev}/stn/*.npy"))]


def model(name):
    m = xmv1.read(open(f"{out}/{name}.dpu", "rb").read())

    def run(hwc, order):
        q = sim.run_model(m, np.ascontiguousarray(hwc.transpose(2, 0, 1)[order]))
        return [qi.astype(np.float32) * 2.0 ** -t.quant.fl for qi, (_, t) in zip(q, m.outputs)]
    return run


def head(path):
    b = open(path, "rb").read()
    assert b[:4] == b"LPRS"
    _, n_in, hid, n_out = np.frombuffer(b[4:20], "<u4")
    f = np.frombuffer(b[20:], "<f4")
    sizes = [hid * n_in, hid, n_out * hid, n_out]
    parts = np.split(f, np.cumsum(sizes)[:-1])
    W1, b1 = parts[0].reshape(hid, n_in), parts[1]
    W2, b2 = parts[2].reshape(n_out, hid), parts[3]
    return lambda maps: W2 @ np.maximum(W1 @ maps.reshape(maps.shape[0], -1).mean(1) + b1, 0) + b2


def box_iou(a, b):
    ax0, ay0 = a.min(0); ax1, ay1 = a.max(0)
    bx0, by0 = b.min(0); bx1, by1 = b.max(0)
    w, h = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - i)


spot, stn, rec = sess("lpr_spotter"), sess("lpr_stn"), sess("lpr_rec")
qspot, qstn, qrec = model("lpr_spotter"), model("lpr_stn"), model("lpr_rec")
qhead = head(f"{out}/lpr_stn_head.bin")
dec = lpr.Decoder(f"{out}/lpr_dec.bin")
truth = open(f"{ev}/plates.txt").read().split()
where = np.load(f"{ev}/quads.npy")
fp_found = both_found = same_text = fp_ok = q_ok = kept = 0
cam_fp = cam_both = 0
cos = []
for k, i in enumerate(ids):
    win = np.load(f"{ev}/spot/{i}.npy")  # RGB pixels as they are: the spotter scales them
    o8, o16 = spot.run(None, {"image": win.astype(np.float32).transpose(2, 0, 1)[None]})
    q8, q16 = qspot(win, [2, 1, 0])  # the camera's planes: B, G, R
    a = lpr.spot_best(o8[0], o16[0], SPOT_SCORE)
    b = lpr.spot_best(q8, q16, SPOT_SCORE)
    hit = lambda d: d is not None and box_iou(d, where[k]) >= 0.5  # noqa: E731
    fp_found += hit(a)
    both_found += hit(a) and hit(b)
    ca = lpr.spot_best(o8[0], o16[0], CAMERA_SCORE)
    cb = lpr.spot_best(q8, q16, CAMERA_SCORE)
    cam_fp += hit(ca)
    cam_both += hit(ca) and hit(cb)

    crop = np.load(f"{ev}/stn/{i}.npy")  # Y, U, V
    r = stn.run(None, {"image": norm(crop)})[0].reshape(-1)
    feat, proj = rec.run(None, {"image": norm(lpr.rectify(crop, G, r))})
    t_fp = dec(feat[0, :, 0, :].T, proj[0, :, 0, :].T)
    rq = qhead(qstn(crop, [0, 1, 2])[0])
    rect = lpr.rectify(crop, G, rq.astype(np.float32))
    # the recognizer once, its streams (feat<k>, proj<k>) joined as the
    # camera joins them
    h = qrec(rect, [0, 1, 2])
    qf = np.concatenate(h[0::2], 2)[:, 0, :].T
    qp = np.concatenate(h[1::2], 2)[:, 0, :].T
    t_q = dec(qf, qp)
    same_text += t_fp == t_q
    fp_ok += t_fp == truth[k]
    q_ok += t_q == truth[k]
    kept += t_fp == truth[k] and t_q == t_fp
    f = feat[0, :, 0, :].T.ravel()
    g = qf.ravel()
    cos.append(float(f @ g / (np.linalg.norm(f) * np.linalg.norm(g) + 1e-12)))
n = len(ids)
rows = ["| check | FP32 against int8 (tools/xmdpu's simulator) |", "|---|---|",
        f"| spotter: the pasted plate found, FP32 | {fp_found}/{n} |",
        f"| spotter: int8 finds it too | {both_found}/{fp_found} |",
        f"| spotter at the camera's {CAMERA_SCORE:.2f}: FP32, and int8 too | "
        f"{cam_fp}/{n}, {cam_both}/{cam_fp} |",
        f"| recognizer: the same text where FP32 reads it right | {kept}/{fp_ok} |",
        f"| recognizer: features, mean cosine similarity | {np.mean(cos):.4f} |",
        f"| recognizer: the same text, all | {same_text}/{n} |",
        f"| synthetic plates read right, FP32 / int8 | {fp_ok}/{n} / {q_ok}/{n} |"]
ok = (fp_found >= FIND * n and both_found >= PASS * fp_found
      and cam_both >= CAMERA_PASS * cam_fp and fp_ok >= READ_FP * n
      and kept >= READ * fp_ok and np.mean(cos) >= COS)
open(f"{out}/lpr_eval.md", "w").write("\n".join(rows) + "\n")
print("\n".join(rows))
sys.exit(0 if ok else 1)
