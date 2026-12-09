#!/usr/bin/env python
"""Export the chosen v2 classifier (5 held-out fold models) to ONNX fp32 + INT8.

Chosen on out-of-fold CV / val evidence only: each OOF crop is scored by the fold
model that did not train on it. The single all-CV checkpoint has no unbiased
validation and the frozen test is closed.

Run from the repo root:
    python scripts/26_export_ensemble_onnx.py
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantFormat, QuantType, quant_pre_process, quantize_static
from PIL import Image
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys_path = str(ROOT)
import sys  # noqa: E402
sys.path.insert(0, sys_path)
from src.dataset import NUM_CLASSES, make_transform  # noqa: E402

H, W = 160, 288
TF = make_transform(False, (H, W))
OUT = ROOT / "runs/phase4/det_final/ensemble"


class Reader:
    def __init__(self, arr, name="input"):
        self.it = iter([{name: arr[i:i + 1]} for i in range(len(arr))])

    def get_next(self):
        return next(self.it, None)


def load_net(path):
    m = models.resnet18()
    m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def calibration():
    import pandas as pd
    df = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    cv = df[df.split == "cv"]
    # CV crops only, deterministic sample; labels are not used.
    return np.stack([TF(Image.open(ROOT / "data_build" / p).convert("RGB")).numpy()
                     for p in cv.path_enh.sample(min(150, len(cv)), random_state=1)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    calib = calibration()
    manifest = {"selected": "ensemble of 5 held-out fold models (OOF CV / val evidence)",
                "models": []}
    for fold in range(5):
        net = load_net(ROOT / f"runs/phase4/enh_v2_val{fold}/model.pt")
        fp32 = OUT / f"fold{fold}_fp32.onnx"
        pre = OUT / f"fold{fold}_pre.onnx"
        int8 = OUT / f"fold{fold}_int8.onnx"
        torch.onnx.export(net, torch.zeros(1, 3, H, W), str(fp32), input_names=["input"],
                          output_names=["logits"], dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}},
                          opset_version=17, dynamo=False)
        quant_pre_process(str(fp32), str(pre))
        from onnxruntime.quantization import CalibrationDataReader
        class R(Reader, CalibrationDataReader):
            pass
        quantize_static(str(pre), str(int8), R(calib), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        per_channel=True)
        pre.unlink(missing_ok=True)
        for label, path in (("fp32", fp32), ("int8", int8)):
            s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            assert s.get_inputs()[0].name == "input"
        manifest["models"].append({"fold": fold, "fp32": str(fp32.relative_to(ROOT)),
                                   "int8": str(int8.relative_to(ROOT)),
                                   "fp32_mb": round(fp32.stat().st_size / 1e6, 1),
                                   "int8_mb": round(int8.stat().st_size / 1e6, 1)})
        print(f"fold {fold}: fp32 {manifest['models'][-1]['fp32_mb']} MB, "
              f"int8 {manifest['models'][-1]['int8_mb']} MB")
    out = OUT / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
