#!/usr/bin/env python
"""Fair classifier benchmark: warm sessions, 16 intra_op threads, 10-crop batches."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml
from PIL import Image
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import NUM_CLASSES, make_transform  # noqa: E402
from src.preprocess import enhance_rgb  # noqa: E402

TF = make_transform(False, (160, 288))
THREADS = os.cpu_count() or 4


def opts():
    o = ort.SessionOptions()
    o.intra_op_num_threads = THREADS
    o.inter_op_num_threads = 1
    return o


def load_torch(path):
    m = models.resnet18()
    m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def batch():
    import pandas as pd
    fx = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    fx = fx[(fx.fold == 1)].head(10)
    return torch.stack([TF(Image.fromarray(enhance_rgb(Image.open(ROOT / "data_build" / p).convert("RGB"))))
                        for p in fx.path_enh])


def main():
    x = batch()
    nets_pt = [load_torch(ROOT / f"runs/phase4/enh_v2_val{i}/model.pt") for i in range(5)]
    sess_fp = [ort.InferenceSession(str(ROOT / f"runs/phase4/det_final/ensemble/fold{i}_fp32.onnx"),
                                   opts(), providers=["CPUExecutionProvider"]) for i in range(5)]
    sess_i8 = [ort.InferenceSession(str(ROOT / f"runs/phase4/det_final/ensemble/fold{i}_int8.onnx"),
                                   opts(), providers=["CPUExecutionProvider"]) for i in range(5)]

    def torch5():
        with torch.no_grad():
            return torch.stack([torch.softmax(n(x), 1) for n in nets_pt]).mean(0)

    def onnx5(sessions):
        lg = np.stack([s.run(None, {"input": x.numpy()})[0] for s in sessions]).mean(0)
        e = np.exp(lg - lg.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    runners = {"torch_ens_pt": torch5,
               "onnx_fp32_ens": lambda: onnx5(sess_fp),
               "onnx_int8_ens": lambda: onnx5(sess_i8),
               "torch_single_pt": lambda: torch5_single(),
               "onnx_fp32_single": lambda: onnx5(sess_fp[:1]),
               "onnx_int8_single": lambda: onnx5(sess_i8[:1])}

    def torch5_single():
        with torch.no_grad():
            return torch.softmax(nets_pt[0](x), 1)

    for r in runners.values():          # warm up
        for _ in range(5):
            r()
    timings = {k: [] for k in runners}
    for _ in range(20):
        for k, fn in runners.items():
            t0 = time.perf_counter(); fn(); timings[k].append((time.perf_counter() - t0) * 1000)
    report = {
        "threads": THREADS, "batch": "10 crops", "reps": 20, "warmed": True,
        "median_p95_ms": {k: {"median": round(float(np.median(v)), 1),
                              "p95": round(float(np.percentile(v, 95)), 1)}
                          for k, v in timings.items()},
    }
    out = ROOT / "runs/phase4/det_final/classifier_benchmark.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
