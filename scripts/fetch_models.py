#!/usr/bin/env python
"""Verify and unpack dist/strand_v2_models.zip (local path or URL) into the repo.

    python scripts/fetch_models.py dist/strand_v2_models.zip
    python scripts/fetch_models.py https://example.org/strand_v2_models.zip
"""
import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="local zip path or URL")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    a = ap.parse_args()
    if a.source.startswith(("http://", "https://")):
        data = urlopen(a.source, timeout=120).read()
    else:
        data = Path(a.source).read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        manifest = json.loads(z.read("manifest.json"))
        for entry in manifest["files"]:
            raw = z.read(entry["path"])
            got = sha256_bytes(raw)
            if got != entry["sha256"]:
                raise SystemExit(f"SHA256 mismatch for {entry['path']}: {got} != {entry['sha256']}")
            dst = ROOT / entry["path"]
            if dst.exists() and not a.force:
                print(f"exists (skipped): {entry['path']}")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(raw)
            print(f"verified + installed: {entry['path']}")
    print("All files verified.")


if __name__ == "__main__":
    main()
