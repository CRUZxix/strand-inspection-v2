#!/usr/bin/env python
"""Phase 4 step 1: apply approved label corrections and build dataset_fixed_v2.

- Records approved/rejected status in data_build/label_corrections_proposed.csv.
- Applies only APPROVED corrections to data_build/dataset_fixed.csv.
- Adds label_uncertain=1 for the REJECTED (uncertain) crops.
- Rebuilds crops_v2/ and processed_v2/{enh,cs3}/ from the corrected bboxes on the
  EXIF-transposed YOLO images (the original data_build/crops PNGs are stale for
  the 8 re-boxed packets).
- Asserts packet-level splits and cv_fold are unchanged from splits.json.

Run from the repo root:
    python scripts/17_build_v2_dataset.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess import make_variants  # noqa: E402


def packet_folder(fold: int) -> str:
    """Map the frozen fold number to the YOLO image folder."""
    return "test" if fold == 0 else ("val" if fold == 1 else "train")


def main() -> None:
    corr_path = ROOT / "data_build/label_corrections_proposed.csv"
    corr = pd.read_csv(corr_path)
    if "status" not in corr.columns:
        corr["status"] = "pending"
    approved = [
        ("111055_88F7", 1, 1), ("110712_36FC", 1, 2), ("110735_C425", 2, 2),
        ("110846_420C", 5, 2), ("110908_87B1", 5, 1), ("110122_7E44", 1, 2),
        ("110637_5908", 1, 1),
    ]
    rejected = [("124916_6A5E", 3, 1), ("130738_FF0E", 1, 1)]
    an = {(f"PKT_20261027_{s}", r, c) for s, r, c in approved}
    rn = {(f"PKT_20261027_{s}", r, c) for s, r, c in rejected}
    for i, row in corr.iterrows():
        key = (row["packet"], int(row["row"]), int(row["col"]))
        if key in an:
            corr.at[i, "status"] = "approved"
        elif key in rn:
            corr.at[i, "status"] = "rejected_uncertain"
        else:
            raise ValueError(f"Unknown correction {key}")
    corr.to_csv(corr_path, index=False)
    print(f"Audit trail updated: {corr['status'].value_counts().to_dict()}")

    fx = pd.read_csv(ROOT / "data_build/dataset_fixed.csv")
    splits = json.loads((ROOT / "data_build/splits.json").read_text(encoding="utf-8"))
    # Assert packet-level splits and cv_fold are unchanged BEFORE any edits.
    assert set(splits) == set(fx.packet), "packet set differs from splits.json"
    for _, r in fx.iterrows():
        f = int(splits[r.packet])
        assert int(r["fold"]) == f, f"fold changed for {r.packet}"
        exp_cv = -1 if f == 0 else f - 1
        assert int(r.cv_fold) == exp_cv, f"cv_fold changed for {r.packet}"
        exp_split = "test" if f == 0 else "cv"
        assert str(r.split) == exp_split, f"split changed for {r.packet}"
    print("Splits and cv_fold asserted unchanged from splits.json (67 packets).")

    out = fx.copy()
    out["label_uncertain"] = 0
    for key in an:
        m = (out.packet == key[0]) & (out.row == key[1]) & (out.col == key[2])
        assert m.sum() == 1, key
        c = corr[(corr.packet == key[0]) & (corr.row == key[1]) & (corr.col == key[2])].iloc[0]
        new = int(c.proposed_count)
        out.loc[m, "strand_count"] = new
        out.loc[m, "status"] = "GOOD" if new == 4 else "DEFECT"
        out.loc[m, "defect_type"] = "none" if new == 4 else f"strand_count_{new}"
        out.loc[m, "is_defect"] = 0 if new == 4 else 1
    for key in rn:
        m = (out.packet == key[0]) & (out.row == key[1]) & (out.col == key[2])
        assert m.sum() == 1, key
        out.loc[m, "label_uncertain"] = 1
    assert (out.strand_count == 0).sum() == 0, "class 0 must be absent after corrections"
    print(f"strand_count distribution: {out.strand_count.value_counts().sort_index().to_dict()}")
    print(f"label_uncertain=1: {int(out.label_uncertain.sum())} crops")

    # Rebuild crops + processed variants from the corrected bboxes.
    crops_dir = ROOT / "data_build/crops_v2"
    crops_dir.mkdir(parents=True, exist_ok=True)
    proc = ROOT / "data_build/processed_v2"
    for v in ("enh", "cs3"):
        (proc / v).mkdir(parents=True, exist_ok=True)
    cache = {}
    paths = []
    for i, r in out.iterrows():
        pkt = str(r.packet)
        if pkt not in cache:
            cache[pkt] = Image.open(
                ROOT / "data_build/yolo/images" / packet_folder(int(r["fold"])) / f"{pkt}.jpg"
            ).convert("RGB")
        im = cache[pkt]
        box = (int(round(im.width * float(r.bbox_x1) / 1000.0)),
               int(round(im.height * float(r.bbox_y1) / 1000.0)),
               int(round(im.width * float(r.bbox_x2) / 1000.0)),
               int(round(im.height * float(r.bbox_y2) / 1000.0)))
        crop = im.crop(box)
        stem = f"{pkt}_R{int(r.row)}C{int(r.col)}"
        rel_crop = f"crops_v2/{stem}.png"
        crop.save(ROOT / "data_build" / rel_crop)
        variants = make_variants(crop)
        for v in ("enh", "cs3"):
            cv2.imwrite(str(proc / v / f"{stem}.png"), cv2.cvtColor(variants[v], cv2.COLOR_RGB2BGR))
        paths.append((f"crops_v2/{stem}.png", f"processed_v2/enh/{stem}.png", f"processed_v2/cs3/{stem}.png"))
        if (i + 1) % 200 == 0:
            print(f"  rebuilt {i + 1}/{len(out)} crops")

    out["crop_path"] = [p[0] for p in paths]
    out["path_enh"] = [p[1] for p in paths]
    out["path_cs3"] = [p[2] for p in paths]
    dst = ROOT / "data_build/dataset_fixed_v2.csv"
    out.to_csv(dst, index=False)
    print(f"Wrote {dst} ({len(out)} rows)")
    print(f"Rebuilt {len(out)} crops_v2 + processed_v2/enh + processed_v2/cs3")


if __name__ == "__main__":
    main()
