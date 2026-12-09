#!/usr/bin/env python
r"""Inspect one NEW packet photo with the trained model(s) and save an annotated picture.

  python scripts/04_predict.py path\to\photo.jpg
  python scripts/04_predict.py photo.jpg --models runs/phase4/enh_val0/model.pt --open

Logic lives in src/infer.py (shared with app_local.py). Default model: runs/phase4/enh_final/model_int8.onnx
(else model.pt, else the legacy enh_val* fold ensemble). Several .pt --models are averaged. Component verdict: count 4 = GOOD, other
count = DEFECT, max-prob < --conf = UNCERTAIN (threshold NOT yet tuned). Packet PASSES
only if all 10 are GOOD.
"""
import argparse, os, sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.infer import (TorchClassifier, inspect_packet, load_classifier, load_models,  # noqa: E402
                       render)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--conf", type=float, default=0.6)
    ap.add_argument("--out", default="runs/predictions")
    ap.add_argument("--open", action="store_true", help="open the result image when done")
    ap.add_argument("--pipeline", choices=["v1", "v2"], default="v1",
                    help="v1 (default): fixed 5x2 grid + old classifier; v2: detector + layout + v2 classifier")
    ap.add_argument("--product", default="default", help="product config name for --pipeline v2")
    a = ap.parse_args()

    if a.pipeline == "v2":
        from src.pipeline import inspect_packet_v2, render_v2
        im = Image.open(a.image)
        result = inspect_packet_v2(im, product_name=a.product)
        print(f"layout={result['layout']} detected={result['detected_count']} "
              f"verdict={result['packet_verdict']} reasons={result['reasons']}")
        d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
        fp = d / f"{Path(a.image).stem}_result_v2.png"
        render_v2(result, im).save(fp)
        print(f"PACKET {result['packet_verdict']}   saved: {fp}")
        if a.open:
            os.startfile(fp)
        return

    if a.models and all(m.endswith(".pt") for m in a.models):
        clf = TorchClassifier(load_models(a.models))          # explicit .pt model(s): ensemble if >1
    else:
        clf = load_classifier(a.models[0] if a.models else None)  # .onnx, or final model, or legacy folds
    out = inspect_packet(Image.open(a.image), clf, a.conf)
    print("timing (ms):", out["timing_ms"])
    print("yellow background detected: table-rejecting mask" if out["table_mode"] else "standard localisation")

    print("\ncount matrix (rows x cols):")
    by = {(r["row"], r["col"]): r for r in out["results"]}
    for rr in range(1, 6):
        print("  " + "   ".join(f"{by[(rr, cc)]['pred']}/{by[(rr, cc)]['verdict'][0]}" for cc in (1, 2)))
    d = Path(a.out); d.mkdir(parents=True, exist_ok=True)
    fp = d / f"{Path(a.image).stem}_result.png"; render(out).save(fp)
    print(f"PACKET {'PASS' if out['passed'] else 'FAIL'}   saved: {fp}")
    if a.open:
        os.startfile(fp)


if __name__ == "__main__":
    main()
