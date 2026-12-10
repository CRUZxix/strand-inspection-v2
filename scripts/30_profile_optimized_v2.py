#!/usr/bin/env python
"""Profile the OPTIMISED v2 pipeline stage by stage on real val (no test).

Fixes: downscale each photo once (max side 1280), ONNX Runtime detector with
warm sessions, crop-only `enhance_rgb` (no cs3 variants), crops/tensors reused
across the single model and the ensemble.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import yaml
from PIL import Image
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import NUM_CLASSES, make_transform  # noqa: E402
from src.layout import assign_grid  # noqa: E402
from src.preprocess import enhance_rgb  # noqa: E402

TF = make_transform(False, (160, 288))
DET_CFG = yaml.safe_load((ROOT / "configs/detector_infer.yaml").read_text())
MAX_SIDE = 1280
IMGSZ = 640
THREADS = os.cpu_count() or 4


def opts():
    o = ort.SessionOptions()
    o.intra_op_num_threads = THREADS
    o.inter_op_num_threads = 1
    return o


def load_detector():
    return ort.InferenceSession(str(ROOT / "runs/detector/v2_n_final/best.onnx"),
                                opts(), providers=["CPUExecutionProvider"])


def load_torch(path):
    m = models.resnet18()
    m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def read_resize(image):
    """Downscale once, then letterbox to 640x640 (RGB, float 0..1, NCHW)."""
    w, h = image.size
    s = min(1.0, MAX_SIDE / max(w, h))
    small = image.resize((int(w * s), int(h * s)), Image.Resampling.BILINEAR) if s < 1 else image
    sw, sh = small.size
    r = min(IMGSZ / sw, IMGSZ / sh)
    nw, nh = int(sw * r), int(sh * r)
    dw, dh = (IMGSZ - nw) / 2, (IMGSZ - nh) / 2
    arr = np.asarray(small.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    canvas = np.full((IMGSZ, IMGSZ, 3), 114 / 255.0, dtype=np.float32)
    canvas[int(dh):int(dh) + nh, int(dw):int(dw) + nw] = arr
    return small, np.transpose(canvas, (2, 0, 1))[None], r, dw, dh


def detect(sess, x, r, dw, dh):
    out = sess.run(None, {"images": x})[0][0]            # (5, 8400): cx,cy,w,h,conf
    cx, cy, bw, bh, conf = out
    keep = conf >= float(DET_CFG["conf"])
    xs = (cx[keep] - dw) / r
    ys = (cy[keep] - dh) / r
    ws = bw[keep] / r
    hs = bh[keep] / r
    boxes = np.column_stack([xs - ws / 2, ys - hs / 2, xs + ws / 2, ys + hs / 2])
    if len(boxes):
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), conf[keep].tolist(),
                               float(DET_CFG["conf"]), float(DET_CFG["nms_iou"]))
        boxes = boxes[np.asarray(idx).reshape(-1)] if len(idx) else np.zeros((0, 4))
    return [tuple(map(float, b)) for b in boxes]


def classify_torch(nets, xs):
    with torch.no_grad():
        return torch.stack([torch.softmax(n(xs), 1) for n in nets]).mean(0).numpy()


def classify_onnx(sessions, xs):
    logits = np.stack([s.run(None, {"input": xs.numpy()})[0] for s in sessions]).mean(0)
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    det = load_detector()
    imgs = [Image.open(p).convert("RGB") for p in
            sorted((ROOT / "data_build/yolo/images/val").glob("*.jpg"))]
    single = [load_torch(ROOT / "runs/phase4/det_final/model.pt")]
    ens_pt = [load_torch(ROOT / f"runs/phase4/enh_v2_val{i}/model.pt") for i in range(5)]
    st = {k: [] for k in ("read_resize", "detector", "assign_grid", "crop",
                          "preprocess", "classify_single", "classify_ensemble")}
    total = {k: [] for k in ("single", "ensemble")}
    # warm up
    for im in imgs[:2]:
        _, x, r, dw, dh = read_resize(im)
        boxes = detect(det, x, r, dw, dh)
        if boxes:
            _ = assign_grid(boxes)
    for rep in range(20):
        im = imgs[rep % len(imgs)]
        t0 = time.perf_counter()
        small, x, r, dw, dh = read_resize(im)
        t1 = time.perf_counter()
        boxes = detect(det, x, r, dw, dh)
        t1b = time.perf_counter()
        grid = assign_grid(boxes)
        t2 = time.perf_counter()
        crops = []
        for a in grid["assignments"]:
            x1, y1 = max(0, int(a["bbox"][0])), max(0, int(a["bbox"][1]))
            x2, y2 = min(small.width, int(a["bbox"][2])), min(small.height, int(a["bbox"][3]))
            crops.append(small.crop((x1, y1, x2, y2)) if x2 - x1 >= 8 and y2 - y1 >= 8
                         else small.crop((0, 0, 8, 8)))
        t3 = time.perf_counter()
        xs = torch.stack([TF(Image.fromarray(enhance_rgb(c))) for c in crops]) if crops \
            else torch.zeros(1, 3, 160, 288)
        t4 = time.perf_counter()
        p1 = classify_torch(single, xs)
        t5 = time.perf_counter()
        p2 = classify_torch(ens_pt, xs)
        t6 = time.perf_counter()
        st["read_resize"].append((t1 - t0) * 1000)
        st["detector"].append((t1b - t1) * 1000)
        st["assign_grid"].append((t2 - t1b) * 1000)
        st["crop"].append((t3 - t2) * 1000)
        st["preprocess"].append((t4 - t3) * 1000)
        st["classify_single"].append((t5 - t4) * 1000)
        st["classify_ensemble"].append((t6 - t5) * 1000)
        total["single"].append((t5 - t0) * 1000)
        total["ensemble"].append((t6 - t0) * 1000)

    def stat(v):
        return {"median": round(float(np.median(v)), 1), "p95": round(float(np.percentile(v, 95)), 1)}
    report = {
        "note": "real val, 20 reps, warm ONNX detector, max side 1280, crop-only enhance, reused tensors",
        "cpu_threads": THREADS,
        "total_ms": {k: stat(v) for k, v in total.items()},
        "stages_ms": {k: stat(v) for k, v in st.items()},
    }
    out = ROOT / "runs/phase4/det_final/latency_optimized.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
