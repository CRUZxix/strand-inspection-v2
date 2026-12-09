"""PyTorch dataset over data_build/dataset.csv (packet-level splits come from the CSV)."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1] / "data_build"
NUM_CLASSES = 6          # strand count 0..5
GOOD_CLASS = 4
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def load_table(variant="enh"):
    df = pd.read_csv(ROOT / "dataset.csv")
    df["path"] = df[f"path_{variant}"].map(lambda p: str(ROOT / p))
    df["label"] = df["strand_count"].astype(int)
    return df


def get_split(df, val_fold, use_test=False):
    """Packet-level: test = split=='test'; val = one cv_fold; train = remaining cv folds."""
    cv = df[df.split == "cv"]
    if use_test:  # final eval: train on all CV, evaluate on frozen test
        return cv, None, df[df.split == "test"]
    return cv[cv.cv_fold != val_fold], cv[cv.cv_fold == val_fold], None


def make_transform(train, size=(160, 288)):
    """size=(H,W); crops are ~1.8:1 landscape. Light augmentation only."""
    aug = []
    if train:
        aug = [T.RandomHorizontalFlip(),
               T.RandomAffine(degrees=3, translate=(0.03, 0.03), scale=(0.95, 1.05)),
               T.ColorJitter(brightness=0.15, contrast=0.15)]
    return T.Compose([T.Resize(size), *aug, T.ToTensor(), T.Normalize(MEAN, STD)])


class StrandDataset(Dataset):
    def __init__(self, df, train=False, size=(160, 288)):
        self.df = df.reset_index(drop=True)
        self.tf = make_transform(train, size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(r["path"]).convert("RGB")), int(r["label"])


def class_weights(labels, n=NUM_CLASSES):
    """Inverse-frequency, normalised; absent classes get weight 0."""
    c = torch.bincount(torch.tensor(labels), minlength=n).float()
    return torch.where(c > 0, c.sum() / (n * c.clamp(min=1)), torch.zeros_like(c))


# ---------------------------------------------------------------------------
# Phase 4 v2 additions: corrected labels, rebuilt crops, GT-box jitter.
# The original load_table/get_split above are left untouched for the old model.
# ---------------------------------------------------------------------------
import json  # noqa: E402
import numpy as np  # noqa: E402


def load_table_v2(variant="enh", source="gt_jitter"):
    """Load dataset_fixed_v2.csv with rebuilt crops.

    `source='gt_jitter'` marks the table for jittered-GT training: caller should
    filter label_uncertain==1 out of TRAINING. Evaluation keeps all rows so the
    main metrics and the with-uncertain metrics can both be reported.
    """
    df = pd.read_csv(ROOT / "dataset_fixed_v2.csv")
    df["path"] = df[f"path_{variant}"].map(lambda p: str(ROOT / p))
    df["label"] = df["strand_count"].astype(int)
    df["source"] = source
    return df


def get_split_v2(df, val_fold, use_test=False):
    """Packet-level split identical to get_split, using the frozen v2 CSV columns."""
    assert set(df["split"].unique()) <= {"cv", "test"}, "unexpected split values"
    cv = df[df.split == "cv"]
    if use_test:
        return cv, None, df[df.split == "test"]
    return cv[cv.cv_fold != val_fold], cv[cv.cv_fold == val_fold], None


def packet_path(row) -> Path:
    """Return the EXIF-transposed packet image for a v2 table row."""
    fold = int(row["fold"])
    folder = "test" if fold == 0 else ("val" if fold == 1 else "train")
    return ROOT.parent / "data_build/yolo/images" / folder / f"{row['packet']}.jpg"


class JitterDataset(Dataset):
    """Train crops cut from GT boxes perturbed by the measured detector error.

    Offsets and width/height ratios are sampled empirically from
    runs/detector/v2_n_final/val_diag/box_error_v2.json (measured on real val at
    the chosen detector settings). This never uses detector boxes on train images.
    """

    def __init__(self, df, size=(160, 288), seed=0):
        self.df = df.reset_index(drop=True)
        self.tf = make_transform(True, size)
        stats_path = ROOT.parent / "runs/detector/v2_n_final/val_diag/box_error_v2.json"
        stats = json.loads(stats_path.read_text())
        self.offsets = np.array(stats["offsets"], dtype=float)
        self.ratios_w = np.array(stats["ratios_w"], dtype=float)
        self.ratios_h = np.array(stats["ratios_h"], dtype=float)
        self.rng = np.random.default_rng(seed)
        self._imgs = {}

    def __len__(self):
        return len(self.df)

    def _image(self, row):
        key = str(row["packet"])
        if key not in self._imgs:
            self._imgs[key] = Image.open(packet_path(row)).convert("RGB")
        return self._imgs[key]

    def _jittered_crop(self, row):
        im = self._image(row)
        W, H = im.size
        x1 = W * float(row["bbox_x1"]) / 1000.0
        y1 = H * float(row["bbox_y1"]) / 1000.0
        x2 = W * float(row["bbox_x2"]) / 1000.0
        y2 = H * float(row["bbox_y2"]) / 1000.0
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        bw, bh = x2 - x1, y2 - y1
        ang = self.rng.uniform(-np.pi, np.pi)
        off = float(self.rng.choice(self.offsets)) * min(bw, bh)
        rw = float(self.rng.choice(self.ratios_w))
        rh = float(self.rng.choice(self.ratios_h))
        nw, nh = max(8.0, bw * rw), max(8.0, bh * rh)
        ncx = np.clip(cx + off * np.cos(ang), nw / 2.0, W - nw / 2.0)
        ncy = np.clip(cy + off * np.sin(ang), nh / 2.0, H - nh / 2.0)
        box = (int(ncx - nw / 2.0), int(ncy - nh / 2.0),
               int(ncx + nw / 2.0), int(ncy + nh / 2.0))
        crop = im.crop(box)
        if crop.width < 8 or crop.height < 8:
            crop = im.crop((int(x1), int(y1), int(x2), int(y2)))
        return crop

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(self._jittered_crop(r)), int(r["label"])
