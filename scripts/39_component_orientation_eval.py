"""A4: val crop orientation study (old always-CCW vs new both-direction + flip)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import NUM_CLASSES, make_transform  # noqa: E402
from src.pipeline import _classify_variants, canonicalise_crop  # noqa: E402

TF = make_transform(False, (160, 288))


def main():
    m = models.resnet18()
    m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
    m.load_state_dict(torch.load(ROOT / "runs/phase4/enh_v2_val0/model.pt", map_location="cpu"))
    m.eval()
    from src.pipeline import _TorchNet
    nets = [_TorchNet(ROOT / "runs/phase4/enh_v2_val0/model.pt")]
    fx = pd.read_csv(ROOT / "data_build/dataset_fixed_v2.csv")
    val = fx[fx.fold == 1]
    crops = [Image.open(ROOT / "data_build" / p).convert("RGB") for p in val.path_enh]
    y = val.strand_count.values

    def predict(imgs):
        with torch.no_grad():
            return torch.softmax(m(torch.stack([TF(c) for c in imgs])), 1).argmax(1).numpy()

    report = {"split": "real val only (fold-0 model)", "n": len(y)}
    for name, rot in (("0", 0), ("90cw", -90), ("90ccw", 90), ("180", 180)):
        rotated = [c.rotate(rot, expand=True) if rot else c for c in crops]
        old = predict([canonicalise_crop(c) for c in rotated])
        new = [_classify_variants(c, nets, 0.70) for c in rotated]
        new_pred = np.array([r["pred"] for r in new])
        report[name] = {
            "old_always_ccw_acc": round(float((old == y).mean()), 4),
            "new_both_directions_acc": round(float((new_pred == y).mean()), 4),
            "new_low_disagree": int(sum(r["low_disagree"] for r in new)),
        }
    out = ROOT / "runs/val_eval/component_orientation_v2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
