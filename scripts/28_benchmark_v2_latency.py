#!/usr/bin/env python
"""Benchmark full v2 pipeline latency on CPU (YOLO + assign_grid + classifier).

Uses REAL val images only. Reports median/p95 ms for the single all-CV checkpoint
and for the 5-fold ensemble (torch and deployed ONNX INT8).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml
from PIL import Image
from torchvision import models
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import NUM_CLASSES, make_transform  # noqa: E402
from src.layout import assign_grid  # noqa: E402
from src.pipeline import _crop_image  # noqa: E402
from src.preprocess import make_variants  # noqa: E402

TF = make_transform(False, (160, 288))


def load_torch(path):
    m = models.resnet18()
    m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def classify(nets, xs):
    with torch.no_grad():
        probs = torch.stack([torch.softmax(n(xs), 1) for n in nets]).mean(0)
    return probs


def classify_onnx(sessions, xs):
    logits = np.stack([s.run(None, {"input": xs.numpy()})[0] for s in sessions]).mean(0)
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    cfg = yaml.safe_load((ROOT / "configs/detector_infer.yaml").read_text())
    det = YOLO(str(ROOT / cfg["weights"]))
    imgs = [Image.open(p).convert("RGB") for p in
            sorted((ROOT / "data_build/yolo/images/val").glob("*.jpg"))]
    single = [load_torch(ROOT / "runs/phase4/det_final/model.pt")]
    ens_pt = [load_torch(ROOT / f"runs/phase4/enh_v2_val{i}/model.pt") for i in range(5)]
    ens_onnx = [ort.InferenceSession(str(ROOT / f"runs/phase4/det_final/ensemble/fold{i}_int8.onnx"),
                                     providers=["CPUExecutionProvider"]) for i in range(5)]

    results = {k: [] for k in ("single_pt", "ensemble_pt", "ensemble_onnx_int8")}
    stages = {"detect": [], "prepare": [], "classify": []}
    for rep in range(20):
        img = imgs[rep % len(imgs)]
        t0 = time.perf_counter()
        res = det.predict(img, imgsz=int(cfg["imgsz"]), conf=float(cfg["conf"]),
                          iou=float(cfg["nms_iou"]), verbose=False)[0]
        boxes = [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().tolist()] if len(res.boxes) else []
        t1 = time.perf_counter()
        grid = assign_grid(boxes)
        xs = torch.stack([TF(Image.fromarray(make_variants(_crop_image(img, a["bbox"]))["enh"]))
                          for a in grid["assignments"]]) if grid["assignments"] else torch.zeros(1, 3, 160, 288)
        t2 = time.perf_counter()
        for name, runner in (("single_pt", lambda: classify(single, xs)),
                             ("ensemble_pt", lambda: classify(ens_pt, xs)),
                             ("ensemble_onnx_int8", lambda: classify_onnx(ens_onnx, xs))):
            t3 = time.perf_counter()
            runner()
            results[name].append((time.perf_counter() - t0) * 1000)
            if name == "ensemble_onnx_int8":
                stages["classify"].append((time.perf_counter() - t3) * 1000)
        stages["detect"].append((t1 - t0) * 1000)
        stages["prepare"].append((t2 - t1) * 1000)

    report = {
        "hardware": "CPU-only (see torch/ultralytics log)",
        "note": "full v2 pipeline on real val images, 20 reps, 11 packets cycled",
        "total_ms": {k: {"median": round(float(np.median(v)), 1),
                         "p95": round(float(np.percentile(v, 95)), 1)}
                     for k, v in results.items()},
        "ensemble_onnx_int8_stages_ms": {k: {"median": round(float(np.median(v)), 1),
                                             "p95": round(float(np.percentile(v, 95)), 1)}
                                         for k, v in stages.items()},
    }
    out = ROOT / "runs/phase4/det_final/latency_v2.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
