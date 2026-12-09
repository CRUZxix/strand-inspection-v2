#!/usr/bin/env python
"""Phase 4: end-to-end detector -> assign_grid -> classifier on REAL val.

Reports packets with a component-count mismatch separately from per-crop
accuracy. (row, col) matching uses src.match_boxes (never list order).

Run from the repo root:
    python scripts/20_eval_end_to_end.py
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torchvision import models
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import NUM_CLASSES, make_transform  # noqa: E402
from src.match_boxes import match_boxes_to_labels  # noqa: E402
from src.preprocess import make_variants  # noqa: E402

_spec = importlib.util.spec_from_file_location("eval_detector_val", ROOT / "scripts" / "12c_eval_detector_val.py")
_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eval)
parse_yolo_px = _eval.parse_yolo_px

TF = make_transform(False, (160, 288))


def load_net(paths):
    nets = []
    for p in paths:
        m = models.resnet18()
        m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        nets.append(m.eval())
    return nets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", default="val", help="real split to evaluate (val or test)")
    ap.add_argument("--new-models", nargs="+", default=None)
    ap.add_argument("--out", default="runs/phase4/end_to_end_val.json")
    ap.add_argument("--uncertain-threshold", type=float, default=0.6)
    ap.add_argument("--margin-threshold", type=float, default=0.0)
    a = ap.parse_args()
    new_models = a.new_models or [f"runs/phase4/enh_v2_val{i}/model.pt" for i in range(5)]
    nets = load_net([ROOT / p for p in new_models])
    cfg = yaml.safe_load((ROOT / "configs/detector_infer.yaml").read_text())
    det = YOLO(str(ROOT / cfg["weights"]))

    fx = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    # v2 CSV uses split='cv'/'test'; YOLO folders use train/val/test. fold 1 is YOLO val.
    wanted_fold = 0 if a.split == "test" else 1
    fx = fx[fx.fold == wanted_fold]
    fy = ROOT / "data_build/yolo/labels" / a.split
    img_dir = ROOT / "data_build/yolo/images" / a.split

    n_pkt = n_exact = n_mismatch = n_matched = n_correct = 0
    n_uncertain = 0
    details = []
    all_maxprob, all_margin = [], []
    for p in sorted(img_dir.glob("*.jpg")):
        im = Image.open(p).convert("RGB")
        W, H = im.size
        res = det.predict(im, imgsz=int(cfg["imgsz"]), conf=float(cfg["conf"]),
                          iou=float(cfg["nms_iou"]), agnostic_nms=bool(cfg["agnostic_nms"]),
                          verbose=False)[0]
        boxes = [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().tolist()] if len(res.boxes) else []
        labels = []
        for _, r in fx[fx.packet == p.stem].iterrows():
            labels.append({"packet": p.stem, "row": int(r.row), "col": int(r.col),
                           "label": int(r.strand_count), "uncertain": int(r.label_uncertain),
                           "bbox": [float(r.bbox_x1) / 1000 * W, float(r.bbox_y1) / 1000 * H,
                                    float(r.bbox_x2) / 1000 * W, float(r.bbox_y2) / 1000 * H]})
        m = match_boxes_to_labels(boxes, labels)
        n_pkt += 1
        if len(boxes) == len(labels):
            n_exact += 1
        else:
            n_mismatch += 1
        rc_to_label = {(l["row"], l["col"]): l for l in labels}
        crops, ys, us = [], [], []
        for match in m["matches"]:
            b = match["bbox"]
            crop = im.crop((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
            enh = Image.fromarray(make_variants(crop)["enh"])
            crops.append(TF(enh))
            lab = rc_to_label[(match["row"], match["col"])]
            ys.append(lab["label"]); us.append(lab["uncertain"])
        if crops:
            x = torch.stack(crops)
            with torch.no_grad():
                probs = torch.stack([torch.softmax(n(x), 1) for n in nets]).mean(0)
            preds = probs.argmax(1).numpy()
            sorted_p = torch.sort(probs, 1).values
            maxprob = sorted_p[:, -1].numpy()
            margin = (sorted_p[:, -1] - sorted_p[:, -2]).numpy()
        else:
            preds, maxprob, margin = np.array([]), np.array([]), np.array([])
        pkt_review = False
        for y, pr, u, mp, mg in zip(ys, preds, us, maxprob, margin):
            n_matched += 1
            n_uncertain += int(u)
            if y == pr:
                n_correct += 1
            if mp < a.uncertain_threshold or mg < a.margin_threshold:
                pkt_review = True
        all_maxprob.extend(maxprob.tolist()); all_margin.extend(margin.tolist())
        is_good_pkt = all(int(l["label"]) == 4 for l in labels)
        details.append({"packet": p.stem, "gt_boxes": len(labels), "pred_boxes": len(boxes),
                        "matched": len(m["matches"]), "missing": len(m["missing_labels"]),
                        "extra": len(m["extra_boxes"]), "layout": m["layout"],
                        "good_packet": is_good_pkt, "review": pkt_review,
                        "min_confidence": round(float(min(maxprob)), 4) if len(maxprob) else None})

    report = {
        "split": a.split, "note": "real val end-to-end; val is allowed for tuning, test is not",
        "packets": n_pkt, "exact_count_packets": n_exact, "count_mismatch_packets": n_mismatch,
        "matched_crops": n_matched, "correct_crops": n_correct,
        "crop_accuracy": round(n_correct / max(n_matched, 1), 4),
        "uncertain_crops": n_uncertain,
        "classifier_models": [str(p) for p in new_models],
        "uncertain_threshold": a.uncertain_threshold,
        "margin_threshold": a.margin_threshold,
        "good_packets": sum(d["good_packet"] for d in details),
        "good_packets_review": sum(d["good_packet"] and d["review"] for d in details),
        "count_mismatch_packet_ids": [d["packet"] for d in details
                                      if d["gt_boxes"] != d["pred_boxes"]],
    }
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"report": report, "per_packet": details}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
