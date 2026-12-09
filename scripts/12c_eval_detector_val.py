#!/usr/bin/env python
"""Phase 2b: diagnose detector on REAL val and sweep inference NMS/conf settings.

Never touches test! Used for:
  1. Per-packet val diagnosis (missed, extra, duplicate detections + annotated images).
  2. Sweep over conf, NMS IoU, agnostic_nms, and containment suppression (>70% area
     inside a higher-confidence box) to maximise exact-count accuracy, then F1.

Run from the repo root:
    python scripts/12c_eval_detector_val.py --weights runs/detector/best.pt --diag-dir runs/detector/val_diag
"""
import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_yolo_px(lbl_path: Path, W: int, H: int) -> List[Tuple[float, float, float, float]]:
    boxes = []
    if not lbl_path.exists():
        return boxes
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) < 5:
            continue
        _, xc, yc, w, h = map(float, parts[:5])
        boxes.append(((xc - w * 0.5) * W, (yc - h * 0.5) * H, (xc + w * 0.5) * W, (yc + h * 0.5) * H))
    return boxes


def box_area(b: Tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter_area(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    inter = inter_area(a, b)
    if inter <= 0:
        return 0.0
    return inter / max(box_area(a) + box_area(b) - inter, 1e-6)


def suppress_contained(
    boxes: List[Tuple[float, float, float, float]],
    confs: List[float],
    containment_thr: float = 0.70,
) -> Tuple[List[Tuple[float, float, float, float]], List[float]]:
    """Drop a box if >containment_thr of its area lies inside a higher-confidence box."""
    order = sorted(range(len(boxes)), key=lambda i: confs[i], reverse=True)
    kept_idx: List[int] = []
    for i in order:
        bi = boxes[i]
        ai = max(box_area(bi), 1e-6)
        contained = False
        for k in kept_idx:
            if inter_area(bi, boxes[k]) / ai > containment_thr:
                contained = True
                break
        if not contained:
            kept_idx.append(i)
    return [boxes[i] for i in kept_idx], [confs[i] for i in kept_idx]


def evaluate_split(
    model: YOLO,
    img_dir: Path,
    lbl_dir: Path,
    imgsz: int,
    conf: float,
    nms_iou: float,
    agnostic_nms: bool,
    containment_thr: float = 0.70,
    use_containment: bool = True,
    diag_dir: Path = None,
    verbose_diag: bool = False,
) -> Dict:
    """Evaluate detector with exact-count, P/R/F1, IoU & centre-offset stats."""
    if diag_dir:
        diag_dir.mkdir(parents=True, exist_ok=True)

    exact_pkts = 0
    total_pkts = 0
    tp = 0
    fp = 0
    fn = 0
    ious_matched: List[float] = []
    offsets_norm: List[float] = []

    for img_p in sorted(img_dir.glob("*.jpg")):
        img = Image.open(img_p).convert("RGB")
        W, H = img.size
        gt = parse_yolo_px(lbl_dir / f"{img_p.stem}.txt", W, H)

        res = model.predict(img, imgsz=imgsz, conf=conf, iou=nms_iou, agnostic_nms=agnostic_nms, verbose=False)[0]
        p_boxes = [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().tolist()] if len(res.boxes) else []
        p_confs = [float(c) for c in res.boxes.conf.cpu().tolist()] if len(res.boxes) else []
        if use_containment and p_boxes:
            p_boxes, p_confs = suppress_contained(p_boxes, p_confs, containment_thr)

        total_pkts += 1
        if len(p_boxes) == len(gt):
            exact_pkts += 1

        # Greedy 1-to-1 matching by IoU >= 0.5
        pairs = []
        for gi, gb in enumerate(gt):
            for pi, pb in enumerate(p_boxes):
                v = iou(gb, pb)
                if v >= 0.5:
                    pairs.append((v, gi, pi))
        pairs.sort(reverse=True)
        used_g, used_p = set(), set()
        gt_match_iou = {}
        for v, gi, pi in pairs:
            if gi not in used_g and pi not in used_p:
                used_g.add(gi)
                used_p.add(pi)
                gt_match_iou[gi] = (pi, v)
                ious_matched.append(v)
                gcx, gcy = (gt[gi][0] + gt[gi][2]) * 0.5, (gt[gi][1] + gt[gi][3]) * 0.5
                pcx, pcy = (p_boxes[pi][0] + p_boxes[pi][2]) * 0.5, (p_boxes[pi][1] + p_boxes[pi][3]) * 0.5
                min_dim = max(1.0, min(gt[gi][2] - gt[gi][0], gt[gi][3] - gt[gi][1]))
                offsets_norm.append(float(np.hypot(pcx - gcx, pcy - gcy) / min_dim))

        pkt_tp = len(used_g)
        pkt_fn = len(gt) - pkt_tp
        pkt_fp = len(p_boxes) - pkt_tp
        tp += pkt_tp
        fn += pkt_fn
        fp += pkt_fp

        # Classify unmatched preds as duplicate (IoU>=0.2 with a GT) vs extra
        dups, extras = [], []
        for pi, pb in enumerate(p_boxes):
            if pi in used_p:
                continue
            best_g_iou = max((iou(gb, pb) for gb in gt), default=0.0)
            entry = (pi, round(p_confs[pi], 3), round(best_g_iou, 3))
            if best_g_iou >= 0.20:
                dups.append(entry)
            else:
                extras.append(entry)

        if verbose_diag:
            missed_idx = [gi for gi in range(len(gt)) if gi not in used_g]
            status = "EXACT" if len(p_boxes) == len(gt) else "MISMATCH"
            print(
                f"  {img_p.stem}: GT={len(gt)} Pred={len(p_boxes)} [{status}] | "
                f"missed={missed_idx} | dups(idx,conf,iou)={dups} | extras={extras}"
            )
            if diag_dir and len(p_boxes) != len(gt):
                vis = img.copy()
                d = ImageDraw.Draw(vis)
                for gi, gb in enumerate(gt):
                    d.rectangle(gb, outline="#4aa3ff", width=2)
                for pi, pb in enumerate(p_boxes):
                    col = "#2fd35c" if pi in used_p else "#ff4538"
                    d.rectangle(pb, outline=col, width=3)
                    d.text((pb[0] + 4, pb[1] + 4), f"{p_confs[pi]:.2f}", fill=col)
                d.text((10, 10), f"GT={len(gt)} Pred={len(p_boxes)} dups={len(dups)} extra={len(extras)}", fill="#ff4538")
                vis.thumbnail((1000, 1000))
                vis.save(diag_dir / f"{img_p.stem}_diag.jpg", quality=88)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "packets": total_pkts,
        "gt": tp + fn,
        "pred": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "exact_count_acc": round(exact_pkts / max(total_pkts, 1), 4),
        "mean_iou": round(float(np.mean(ious_matched)), 4) if ious_matched else 0.0,
        "median_offset_norm": round(float(np.median(offsets_norm)), 4) if offsets_norm else 0.0,
        "p95_offset_norm": round(float(np.percentile(offsets_norm, 95)), 4) if offsets_norm else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", default="runs/detector/best.pt")
    ap.add_argument("--yolo", default="data_build/yolo")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--diag-dir", default="runs/detector/val_diag")
    ap.add_argument("--sweep", action="store_true", help="Run full conf x NMS sweep on val")
    args = ap.parse_args()

    model = YOLO(str(ROOT / args.weights))
    img_dir = ROOT / args.yolo / "images" / "val"
    lbl_dir = ROOT / args.yolo / "labels" / "val"

    print(f"=== VAL DIAGNOSIS ({args.weights}, imgsz={args.imgsz}, conf=0.25, iou=0.7) ===")
    base = evaluate_split(
        model, img_dir, lbl_dir, args.imgsz, conf=0.25, nms_iou=0.70,
        agnostic_nms=False, use_containment=False, diag_dir=ROOT / args.diag_dir, verbose_diag=True,
    )
    print("Baseline summary:", base)

    if args.sweep:
        print("\n=== VAL INFERENCE SWEEP (conf x nms_iou x agnostic_nms x containment) ===")
        rows = []
        for conf, nms_iou, agn, cont in itertools.product(
            [0.25, 0.35, 0.45, 0.50, 0.55],
            [0.3, 0.4, 0.5, 0.6],
            [False, True],
            [False, True],
        ):
            r = evaluate_split(
                model, img_dir, lbl_dir, args.imgsz, conf=conf, nms_iou=nms_iou,
                agnostic_nms=agn, use_containment=cont,
            )
            rows.append({"conf": conf, "nms_iou": nms_iou, "agnostic": agn, "contain70": cont, **r})
        rows.sort(key=lambda x: (x["exact_count_acc"], x["f1"]), reverse=True)
        print("Top 12 configs on val (sorted by exact_count_acc, then f1):")
        for r in rows[:12]:
            print(
                f"  conf={r['conf']:.2f} iou={r['nms_iou']:.1f} agn={str(r['agnostic']):5s} cont={str(r['contain70']):5s} | "
                f"exact={r['exact_count_acc']:.4f} f1={r['f1']:.4f} P={r['precision']:.4f} R={r['recall']:.4f} "
                f"pred={r['pred']}/{r['gt']}"
            )
        (ROOT / args.diag_dir / "sweep_val.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
