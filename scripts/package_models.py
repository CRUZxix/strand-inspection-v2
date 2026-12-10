#!/usr/bin/env python
"""Package v2 weights + config into dist/strand_v2_models.zip with SHA256 manifest.

The zip is deliberately NOT committed (gitignore dist/). Use fetch_models.py on a
fresh clone.
"""
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist/strand_v2_models.zip"

FILES = [
    "yolo26n.pt",
    "runs/detector/v2_n_final/best.pt",
    *[f"runs/phase4/enh_v2_val{i}/model.pt" for i in range(5)],
    "configs/detector_infer.yaml",
    "configs/products.yaml",
    "data_build/dataset_fixed_v2.csv",
    "data_build/splits.json",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    missing = [p for p in FILES if not (ROOT / p).exists()]
    if missing:
        raise SystemExit(f"Missing files to package: {missing}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "v2 offline weights: YOLO detector + 5 classifier fold models + config",
        "files": [{"path": p, "sha256": sha256(ROOT / p), "bytes": (ROOT / p).stat().st_size} for p in FILES],
    }
    tmp_manifest = OUT.parent / "manifest.json"
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in FILES:
            z.write(ROOT / p, p)
        z.write(tmp_manifest, "manifest.json")
    tmp_manifest.unlink()
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
