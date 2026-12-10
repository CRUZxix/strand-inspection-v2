#!/usr/bin/env python
"""Report-only run on the 5 regression photos: flexible auto / flexible rot0 / v1.

These photos are regression examples, NOT clean held-out evidence. No tuning,
no labels, no test data, no accuracy percentages.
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

OUT = ROOT / "runs/final_eval/new_layouts"
RUNS = ("flex_auto", "flex_rot0", "v1")


def unique(path: Path) -> Path:
    if not path.exists():
        return path
    i = 2
    while path.with_name(f"{path.stem}_{i}{path.suffix}").exists():
        i += 1
    return path.with_name(f"{path.stem}_{i}{path.suffix}")


def main():
    clf = load_classifier()
    product = load_product("flexible")
    rows = []
    for p in sorted((ROOT / "images/new_random_oreintations").glob("*.jpeg")):
        image = load_image(p)
        for run in RUNS:
            t0 = time.perf_counter()
            if run == "v1":
                res = inspect_packet(image, clf)
                verdict = "PASS" if res["passed"] else "FAIL"
                comps = [{"position": r["position"], "bbox": list(r["px"]),
                          "box_confidence": None, "count": r["pred"],
                          "confidence": round(r["conf"], 4), "status": r["verdict"]}
                         for r in res["results"]]
                reasons = []; warnings = []; layout = "5x2 fixed"; deg = 0; margin = None; scores = []
                annotated = render(res)
            else:
                pr = dict(product, auto_orient=(run == "flex_auto"))
                res = inspect_packet_v2(image, product=pr)
                verdict = res["packet_verdict"]
                comps = [{"position": c["position"], "bbox": c["bbox"],
                          "box_confidence": c["box_confidence"], "count": c["count"],
                          "confidence": c["confidence"], "status": c["status"],
                          "variants": c["variants"]} for c in res["components"]]
                reasons = res["reasons"]; warnings = res["warnings"]
                layout = res["layout"]; deg = res["rotation_deg"]
                margin = res["orientation_margin"]; scores = res["orientation_scores"]
                annotated = render_v2(res, image)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            folder = OUT / run; folder.mkdir(parents=True, exist_ok=True)
            fp = unique(folder / f"{p.stem}_{run}.png"); annotated.save(fp)
            rows.append({"photo": p.name, "run": run, "detected": len(comps), "layout": layout,
                         "rotation": deg, "margin": margin, "scores": scores,
                         "verdict": verdict, "reasons": reasons, "warnings": warnings,
                         "components": comps, "ms": ms, "image": str(fp.relative_to(ROOT))})
            print(f"{p.name} {run:10s} n={len(comps):2d} layout={layout:8s} rot={deg:3d} "
                  f"verdict={verdict:6s} reasons={reasons} {ms} ms", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    thumbs = []
    for rec in rows:
        im = Image.open(ROOT / rec["image"]).convert("RGB"); im.thumbnail((420, 420))
        thumbs.append((rec["photo"], rec["run"], im.copy()))
    cw, ch = 430, 455
    sheet = Image.new("RGB", (cw * len(RUNS), ch * 5), (16, 16, 20))
    d = ImageDraw.Draw(sheet)
    for i, (photo, run, im) in enumerate(thumbs):
        x, y = (i % len(RUNS)) * cw, (i // len(RUNS)) * ch
        d.text((x + 5, y + 4), f"{photo} | {run}", fill="white")
        sheet.paste(im, (x + 5, y + 26))
    sheet.save(OUT / "contact_sheet.jpg", quality=90)
    print(f"Wrote {OUT / 'results.json'} and contact_sheet.jpg")


if __name__ == "__main__":
    main()
