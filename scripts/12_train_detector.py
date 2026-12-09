#!/usr/bin/env python
"""Phase 2: train single-class YOLO component detector with layout robustness.

Combines real TRAIN-split images, 90/180/270 + random-crop real-train
augmentations (dropping boxes <60% visible), and synthetic multi-layout images
from 12b_synth_layouts.py (at --synth-ratio, default 1:1). Never uses val or
test packets for training or synthetic generation.

Evaluates on REAL val images, once on frozen REAL test images, and runs a
layout stress test (rotations, partial crops, yellow-table background) on test
images.

Run from the repo root:
    python scripts/12_train_detector.py --epochs 20 --imgsz 512 --seed 42
"""
import argparse
import importlib.util
import json
import random
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def _load_synth_module():
    spec = importlib.util.spec_from_file_location("synth_layouts", ROOT / "scripts" / "12b_synth_layouts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_yolo_px(lbl_path: Path, W: int, H: int) -> List[Tuple[float, float, float, float]]:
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


def _write_yolo_px(lbl_path: Path, boxes_px: List[Tuple[float, float, float, float]], W: int, H: int) -> None:
    lines = []
    for x1, y1, x2, y2 in boxes_px:
        x1c, y1c = max(0.0, x1), max(0.0, y1)
        x2c, y2c = min(float(W), x2), min(float(H), y2)
        if x2c - x1c < 8 or y2c - y1c < 8:
            continue
        xc = ((x1c + x2c) * 0.5) / W
        yc = ((y1c + y2c) * 0.5) / H
        w = (x2c - x1c) / W
        h = (y2c - y1c) / H
        lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def build_train_mix(yolo_dir: Path, mix_dir: Path, synth_ratio: float, seed: int) -> Dict:
    """Create training dataset mix (real + real_rot_crop + synthetic) while val/test stay REAL."""
    synth_mod = _load_synth_module()
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    if mix_dir.exists():
        shutil.rmtree(mix_dir)
    (mix_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (mix_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)

    real_imgs = sorted((yolo_dir / "images" / "train").glob("*.jpg"))
    n_real = len(real_imgs)
    for p in real_imgs:
        shutil.copy2(p, mix_dir / "images" / "train" / p.name)
        shutil.copy2(yolo_dir / "labels" / "train" / f"{p.stem}.txt", mix_dir / "labels" / "train" / f"{p.stem}.txt")

    # Add 90/180/270 + random-crop (drop <60% visible) real-train augmentations
    n_aug = 0
    for p in real_imgs:
        img = Image.open(p).convert("RGB")
        W, H = img.size
        boxes = _parse_yolo_px(yolo_dir / "labels" / "train" / f"{p.stem}.txt", W, H)
        rot = rng.choice([90, 180, 270])
        r_img, r_boxes = synth_mod.rotate_image_and_boxes(img, boxes, rot)
        if rng.random() < 0.7:
            c_img, c_boxes = synth_mod.random_crop_and_filter(r_img, r_boxes, rng, min_vis=0.60)
        else:
            c_img, c_boxes = r_img, r_boxes
        if c_boxes:
            stem = f"{p.stem}_aug"
            c_img.save(mix_dir / "images" / "train" / f"{stem}.jpg", format="JPEG", quality=92)
            _write_yolo_px(mix_dir / "labels" / "train" / f"{stem}.txt", c_boxes, c_img.width, c_img.height)
            n_aug += 1

    # Add synthetic layouts at synth_ratio relative to real images
    n_synth_target = int(round((n_real + n_aug) * synth_ratio))
    pool = synth_mod.load_train_components(yolo_dir)
    n_synth = 0
    for i in range(n_synth_target):
        s_img, s_boxes = synth_mod.generate_synthetic_sample(pool, rng, np_rng)
        if not s_boxes:
            continue
        stem = f"synth_{i:04d}"
        s_img.save(mix_dir / "images" / "train" / f"{stem}.jpg", format="JPEG", quality=92)
        lines = [f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for xc, yc, w, h in s_boxes]
        (mix_dir / "labels" / "train" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n_synth += 1

    dataset_yaml = {
        "path": str(mix_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": str((yolo_dir / "images" / "val").resolve()).replace("\\", "/"),
        "test": str((yolo_dir / "images" / "test").resolve()).replace("\\", "/"),
        "names": {0: "component"},
    }
    yaml_path = mix_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
    return {"real": n_real, "real_aug": n_aug, "synthetic": n_synth, "total_train": n_real + n_aug + n_synth, "yaml": yaml_path}


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    aa = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    ab = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    return inter / (aa + ab - inter)


def evaluate_exact_count_and_draw(
    model: YOLO,
    img_dir: Path,
    lbl_dir: Path,
    imgsz: int,
    conf: float = 0.25,
    save_dir: Path = None,
) -> Dict:
    """Compute exact-count accuracy and per-box recall at IoU>=0.5 on a folder of images."""
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    exact_matches = 0
    total_packets = 0
    total_gt = 0
    matched_gt = 0
    total_pred = 0

    for img_p in sorted(img_dir.glob("*.jpg")):
        img = Image.open(img_p).convert("RGB")
        W, H = img.size
        gt_boxes = _parse_yolo_px(lbl_dir / f"{img_p.stem}.txt", W, H)
        res = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
        pred_boxes = [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().tolist()] if len(res.boxes) else []

        total_packets += 1
        total_gt += len(gt_boxes)
        total_pred += len(pred_boxes)
        if len(pred_boxes) == len(gt_boxes):
            exact_matches += 1

        used = set()
        for gb in gt_boxes:
            best_i, best_iou = -1, 0.0
            for j, pb in enumerate(pred_boxes):
                if j in used:
                    continue
                v = _iou(gb, pb)
                if v > best_iou:
                    best_iou, best_i = v, j
            if best_iou >= 0.5 and best_i >= 0:
                used.add(best_i)
                matched_gt += 1

        if save_dir:
            vis = img.copy()
            d = ImageDraw.Draw(vis)
            for gb in gt_boxes:
                d.rectangle(gb, outline="#4aa3ff", width=2)
            for pb in pred_boxes:
                d.rectangle(pb, outline="#2fd35c", width=3)
            d.text((10, 10), f"GT={len(gt_boxes)} Pred={len(pred_boxes)}", fill="#2fd35c")
            vis.thumbnail((1000, 1000))
            vis.save(save_dir / f"{img_p.stem}_pred.jpg", quality=88)

    return {
        "packets": total_packets,
        "gt_boxes": total_gt,
        "pred_boxes": total_pred,
        "matched_gt_iou50": matched_gt,
        "recall_iou50": round(matched_gt / max(total_gt, 1), 4),
        "exact_count_accuracy": round(exact_matches / max(total_packets, 1), 4),
    }


def run_stress_test(model: YOLO, yolo_dir: Path, imgsz: int, out_dir: Path, seed: int) -> Dict:
    """Stress-test detector on augmented REAL test packets (never used for training)."""
    synth_mod = _load_synth_module()
    rng = random.Random(seed)
    test_imgs = sorted((yolo_dir / "images" / "test").glob("*.jpg"))
    test_lbls = yolo_dir / "labels" / "test"

    conditions = ["rotate_20", "rotate_90", "partial_crop", "yellow_table_bg"]
    report = {}

    for cond in conditions:
        cond_dir = out_dir / cond
        cond_dir.mkdir(parents=True, exist_ok=True)
        total_gt = 0
        matched_gt = 0
        exact = 0
        n_pkts = 0

        for idx, img_p in enumerate(test_imgs):
            img = Image.open(img_p).convert("RGB")
            W, H = img.size
            gt = _parse_yolo_px(test_lbls / f"{img_p.stem}.txt", W, H)

            if cond == "rotate_20":
                ang = 20.0 if idx % 2 == 0 else -20.0
                aug_img, aug_gt = synth_mod.rotate_image_and_boxes(img, gt, ang)
            elif cond == "rotate_90":
                aug_img, aug_gt = synth_mod.rotate_image_and_boxes(img, gt, 90.0)
            elif cond == "partial_crop":
                aug_img, aug_gt = synth_mod.random_crop_and_filter(img, gt, rng, min_vis=0.60)
            else:
                arr = np.asarray(img).copy()
                bh, bw = int(H * 0.12), int(W * 0.12)
                yellow = np.array([195, 165, 80], dtype=np.uint8)
                arr[:bh, :] = yellow
                arr[-bh:, :] = yellow
                arr[:, :bw] = yellow
                arr[:, -bw:] = yellow
                aug_img, aug_gt = Image.fromarray(arr), gt

            if not aug_gt:
                continue
            res = model.predict(aug_img, imgsz=imgsz, conf=0.25, verbose=False)[0]
            preds = [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().tolist()] if len(res.boxes) else []

            n_pkts += 1
            total_gt += len(aug_gt)
            if len(preds) == len(aug_gt):
                exact += 1
            used = set()
            for gb in aug_gt:
                best_i, best_v = -1, 0.0
                for j, pb in enumerate(preds):
                    if j not in used:
                        v = _iou(gb, pb)
                        if v > best_v:
                            best_v, best_i = v, j
                if best_v >= 0.5 and best_i >= 0:
                    used.add(best_i)
                    matched_gt += 1

            if idx < 3:
                vis = aug_img.copy()
                d = ImageDraw.Draw(vis)
                for gb in aug_gt:
                    d.rectangle(gb, outline="#4aa3ff", width=2)
                for pb in preds:
                    d.rectangle(pb, outline="#2fd35c", width=3)
                d.text((10, 10), f"{cond}: GT={len(aug_gt)} Pred={len(preds)}", fill="#2fd35c")
                vis.thumbnail((900, 900))
                vis.save(cond_dir / f"{img_p.stem}.jpg", quality=88)

        report[cond] = {
            "note": "STRESS TEST ONLY (augmented test images, not real-world new layouts)",
            "packets": n_pkts,
            "gt_boxes": total_gt,
            "recall_iou50": round(matched_gt / max(total_gt, 1), 4),
            "exact_count_accuracy": round(exact / max(n_pkts, 1), 4),
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--yolo", default="data_build/yolo")
    ap.add_argument("--weights", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--synth-ratio", type=float, default=1.0, help="Synthetic:real ratio in training mix")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/detector")
    ap.add_argument("--val-only", action="store_true", help="Evaluate val only (do not touch test)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    yolo_dir = ROOT / args.yolo
    mix_dir = ROOT / "data_build" / "yolo_train_mix"
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    mix_info = build_train_mix(yolo_dir, mix_dir, args.synth_ratio, args.seed)
    print(f"Training mix: {mix_info['real']} real + {mix_info['real_aug']} real_aug + {mix_info['synthetic']} synthetic = {mix_info['total_train']} images")

    est_sec_per_epoch = max(4.0, mix_info["total_train"] * 0.15 * (args.imgsz / 512.0) ** 2)
    est_total_min = (est_sec_per_epoch * args.epochs) / 60.0
    print(f"CPU time estimate: ~{est_sec_per_epoch:.1f}s/epoch -> ~{est_total_min:.1f} min max for {args.epochs} epochs (patience={args.patience}, imgsz={args.imgsz}, bs={args.bs}).")

    model = YOLO(str(ROOT / args.weights) if (ROOT / args.weights).exists() else args.weights)
    t0 = time.time()
    model.train(
        data=str(mix_info["yaml"]),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.bs,
        device="cpu",
        seed=args.seed,
        project=str(out_dir),
        name="train_run",
        exist_ok=True,
        degrees=30.0,
        translate=0.12,
        scale=0.5,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.03,
        hsv_s=0.5,
        hsv_v=0.4,
        mosaic=0.1,
        workers=0,
        verbose=False,
    )
    train_sec = round(time.time() - t0, 1)

    best_src = out_dir / "train_run" / "weights" / "best.pt"
    best_dst = out_dir / "best.pt"
    shutil.copy2(best_src, best_dst)
    best_model = YOLO(str(best_dst))

    val_res = best_model.val(data=str(yolo_dir / "dataset.yaml"), split="val", imgsz=args.imgsz, device="cpu", verbose=False)
    val_extra = evaluate_exact_count_and_draw(best_model, yolo_dir / "images" / "val", yolo_dir / "labels" / "val", args.imgsz)

    test_metrics = None
    stress = None
    if not args.val_only:
        test_res = best_model.val(data=str(yolo_dir / "dataset.yaml"), split="test", imgsz=args.imgsz, device="cpu", verbose=False)
        test_extra = evaluate_exact_count_and_draw(
            best_model, yolo_dir / "images" / "test", yolo_dir / "labels" / "test", args.imgsz,
            save_dir=out_dir / "test_predictions",
        )
        test_metrics = {
            "mAP50": round(float(test_res.box.map50), 4),
            "mAP50_95": round(float(test_res.box.map), 4),
            "precision": round(float(test_res.box.mp), 4),
            "recall": round(float(test_res.box.mr), 4),
            **test_extra,
        }
        stress = run_stress_test(best_model, yolo_dir, args.imgsz, out_dir / "stress_predictions", args.seed)

    onnx_path = None
    try:
        exported = best_model.export(format="onnx", imgsz=args.imgsz, simplify=False)
        onnx_path = str(exported)
    except Exception as e:
        print(f"ONNX export skipped/failed: {e}")

    metrics = {
        "config": vars(args),
        "train_mix": {k: v for k, v in mix_info.items() if k != "yaml"},
        "train_seconds": train_sec,
        "real_val": {
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            **val_extra,
        },
        "real_test": test_metrics,
        "layout_stress_test_on_augmented_test": stress,
        "best_pt": str(best_dst),
        "onnx": onnx_path,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\n=== DETECTOR RESULTS ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
