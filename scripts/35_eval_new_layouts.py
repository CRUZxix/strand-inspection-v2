#!/usr/bin/env python
"""Qualitative v2/v1 check on 4 real new-layout photos. Read-only w.r.t. models.

The photos are NOT added to data_build, labelled, or used for any tuning.
expected_layout is overridden to None IN MEMORY only (configs/products.yaml is
untouched). Results are never overwritten: existing files get a numeric suffix.
"""
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.image_io import load_image  # noqa: E402
from src.infer import inspect_packet, load_classifier, render  # noqa: E402
from src.pipeline import inspect_packet_v2, load_product, render_v2  # noqa: E402

PHOTOS = ROOT / "images/new_random_oreintations"
OUT = ROOT / "runs/layout_eval/new_orientations"
RUNS = ("v2_auto", "v2_rot0", "v1")


def unique_path(path: Path) -> Path:
    """Never overwrite: add _2, _3 ... before the suffix."""
    if not path.exists():
        return path
    i = 2
    while True:
        cand = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not cand.exists():
            return cand
        i += 1


def main():
    base_product = load_product("default")
    product_auto = dict(base_product, expected_layout=None)  # in-memory override only
    product_rot0 = dict(product_auto, auto_orient=False)
    clf = load_classifier()
    records = []
    for photo in sorted(PHOTOS.glob("*.jpeg")):
        image = load_image(photo)
        for run in RUNS:
            t0 = time.perf_counter()
            if run == "v1":
                res = inspect_packet(image, clf)
                verdict = "PASS" if res["passed"] else "FAIL"
                reasons = []
                n = len(res["results"])
                layout = "5x2 (fixed grid)"
                chosen, scores, ambiguous = 0, [], False
                comps = [{"position": r["position"], "row": r["row"], "col": r["col"],
                          "box_confidence": None, "count": r["pred"],
                          "classifier_confidence": round(r["conf"], 4), "status": r["verdict"],
                          "bbox": list(r["px"])} for r in res["results"]]
                annotated = render(res)
            else:
                product = product_auto if run == "v2_auto" else product_rot0
                res = inspect_packet_v2(image, product=product)
                verdict = res["packet_verdict"]
                reasons = res["reasons"]
                n = res["detected_count"]
                layout = res["layout"]
                chosen = res["rotation_deg"]
                scores = res["orientation_scores"]
                ambiguous = res["orientation_ambiguous"]
                comps = [{"id": c["index"], "position": c["position"], "row": c["row"], "col": c["col"],
                          "box_confidence": c["detector_confidence"], "count": c["count"],
                          "classifier_confidence": c["confidence"], "status": c["status"],
                          "bbox": c["bbox"]} for c in res["components"]]
                annotated = render_v2(res, image)
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            folder = OUT / run
            folder.mkdir(parents=True, exist_ok=True)
            fp = unique_path(folder / f"{photo.stem}_{run}.png")
            annotated.save(fp)
            records.append({
                "photo": photo.name, "run": run, "image_size": list(image.size),
                "detected_count": n, "layout": layout, "chosen_rotation_deg": chosen,
                "orientation_scores": scores, "orientation_ambiguous": ambiguous,
                "verdict": verdict, "reasons": reasons, "components": comps,
                "latency_ms": elapsed, "annotated": str(fp.relative_to(ROOT)),
                "box_centres": [{"position": c.get("position", f"#{c.get('id', '?')}"),
                                 "xy": [round((c["bbox"][0] + c["bbox"][2]) / 2, 1),
                                        round((c["bbox"][1] + c["bbox"][3]) / 2, 1)]}
                                for c in comps],
            })
            print(f"{photo.name} {run:8s} n={n:2d} layout={layout:16s} rot={chosen:3d} "
                  f"verdict={verdict:6s} {elapsed:7.1f} ms -> {fp.relative_to(ROOT)}")

    OUT.mkdir(parents=True, exist_ok=True)
    fp = unique_path(OUT / "results.json")
    fp.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Wrote {fp}")

    # Contact sheet: 4 photos x 3 runs, thumbnails side by side.
    thumbs = []
    for rec in records:
        im = Image.open(ROOT / rec["annotated"]).convert("RGB")
        im.thumbnail((420, 420))
        thumbs.append((rec["photo"], rec["run"], im.copy()))
    cw, ch = 430, 455
    sheet = Image.new("RGB", (cw * len(RUNS), ch * 4), (16, 16, 20))
    d = ImageDraw.Draw(sheet)
    for i, (photo, run, im) in enumerate(thumbs):
        pi = i // len(RUNS); ri = i % len(RUNS)
        x, y = ri * cw, pi * ch
        d.text((x + 5, y + 4), f"{photo} | {run}", fill="white")
        sheet.paste(im, (x + 5, y + 26))
    sheet_fp = unique_path(OUT / "contact_sheet.jpg")
    sheet.save(sheet_fp, quality=90)
    print(f"Wrote {sheet_fp}")


if __name__ == "__main__":
    main()
