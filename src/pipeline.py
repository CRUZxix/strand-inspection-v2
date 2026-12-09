"""Phase 5: generalised two-stage packet inspection (v2).

Detector -> order-agnostic (row, col) assignment -> per-crop strand-count
classifier -> per-component and packet verdict. The fixed 5x2 grid localiser is
NOT used here; it remains available as the v1 fallback in src/infer.py.

A missed detection can never look like a pass: a component-count or layout
mismatch, or any UNCERTAIN component, forces REVIEW. Any DEFECT forces FAIL.
"""
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from torchvision import models
from ultralytics import YOLO

from src.dataset import NUM_CLASSES, make_transform
from src.layout import assign_grid
from src.preprocess import make_variants

ROOT = Path(__file__).resolve().parents[1]
TF = make_transform(False, (160, 288))


def load_product(name: str = "default") -> Dict:
    """Load one product config from configs/products.yaml."""
    cfg = yaml.safe_load((ROOT / "configs/products.yaml").read_text(encoding="utf-8"))
    try:
        return cfg["products"][name]
    except KeyError as e:
        raise KeyError(f"Unknown product '{name}'; available: {list(cfg['products'])}") from e


class _TorchNet:
    """Torch checkpoint with a numpy-probability interface."""

    def __init__(self, path):
        m = models.resnet18()
        m.fc = torch.nn.Linear(m.fc.in_features, NUM_CLASSES)
        m.load_state_dict(torch.load(path, map_location="cpu"))
        self.net = m.eval()

    def probs(self, x: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return torch.softmax(self.net(x), 1).numpy()


class _OnnxNet:
    """ONNX checkpoint with the same probability interface (input 'input')."""

    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def probs(self, x: torch.Tensor) -> np.ndarray:
        logits = self.sess.run(None, {"input": x.numpy()})[0]
        e = np.exp(logits - logits.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


def _load_nets(paths: Sequence[str]) -> List:
    """Load .pt or .onnx checkpoints; both expose probs(tensor) -> (N, 6)."""
    nets = []
    for p in paths:
        path = ROOT / p if not Path(p).is_absolute() else Path(p)
        if path.suffix.lower() == ".onnx":
            nets.append(_OnnxNet(path))
        else:
            nets.append(_TorchNet(path))
    return nets


def _crop_image(image: Image.Image, box: Sequence[float]) -> Image.Image:
    """Crop a detected box, clipping to the image bounds."""
    w, h = image.size
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return image.crop((0, 0, min(w, 8), min(h, 8)))
    return image.crop((x1, y1, x2, y2))


def inspect_packet_v2(
    image: Image.Image,
    product: Optional[Dict] = None,
    product_name: str = "default",
) -> Dict:
    """Inspect one packet photo with the generalised two-stage pipeline.

    Returns a structured result: components (bbox, row/col, count, confidence,
    status), the inferred layout/angle, packet_verdict (PASS/FAIL/REVIEW), and
    the reasons for any REVIEW.
    """
    p = dict(product or load_product(product_name))
    det_cfg = yaml.safe_load((ROOT / p.get("detector_config", "configs/detector_infer.yaml")).read_text())
    det = YOLO(str(ROOT / det_cfg["weights"]))
    img = image.convert("RGB")
    res = det.predict(img, imgsz=int(det_cfg["imgsz"]), conf=float(det_cfg["conf"]),
                      iou=float(det_cfg["nms_iou"]),
                      agnostic_nms=bool(det_cfg.get("agnostic_nms", False)), verbose=False)[0]
    if len(res.boxes):
        boxes = [tuple(map(float, b)) for b in res.boxes.xyxy.cpu().tolist()]
        confs = [float(c) for c in res.boxes.conf.cpu().tolist()]
    else:
        boxes, confs = [], []
    grid = assign_grid(boxes)
    assignments = grid["assignments"]

    nets = _load_nets(p["classifier_checkpoints"])
    expected = int(p["expected_strand_count"])
    thr = float(p["uncertain_threshold"])
    reasons: List[str] = []

    comps: List[Dict] = []
    if assignments:
        xs = torch.stack([TF(Image.fromarray(make_variants(_crop_image(img, a["bbox"]))["enh"]))
                          for a in assignments])
        probs = np.stack([n.probs(xs) for n in nets]).mean(0)
        preds = probs.argmax(1)
        maxprob = probs.max(1)
        margin = np.sort(probs, 1)[:, -1] - np.sort(probs, 1)[:, -2]
        for i, a in enumerate(assignments):
            conf = float(maxprob[i])
            pred = int(preds[i])
            if conf < thr or margin[i] < float(p.get("margin_threshold", 0.0)):
                status = "UNCERTAIN"
            elif pred == expected:
                status = "GOOD"
            else:
                status = "DEFECT"
            comps.append({
                "index": int(a["index"]), "bbox": [float(v) for v in a["bbox"]],
                "row": int(a["row"]), "col": int(a["col"]), "position": a["position"],
                "count": pred, "confidence": round(conf, 4), "status": status,
                "detector_confidence": round(confs[a["index"]], 4) if a["index"] < len(confs) else None,
            })

    comps.sort(key=lambda c: (c["row"], c["col"]))

    expected_count = p.get("expected_component_count")
    if expected_count is not None and len(boxes) != int(expected_count):
        reasons.append(f"component_count_mismatch: detected {len(boxes)} != expected {expected_count}")
    expected_layout = p.get("expected_layout")
    if expected_layout and grid["layout"] != str(expected_layout):
        reasons.append(f"layout_mismatch: inferred {grid['layout']} != expected {expected_layout}")
    statuses = {c["status"] for c in comps}
    if "DEFECT" in statuses:
        verdict = "FAIL"
    elif reasons or "UNCERTAIN" in statuses:
        verdict = "REVIEW"
        if "UNCERTAIN" in statuses:
            reasons.append("uncertain_component")
    else:
        verdict = "PASS"
    return {
        "packet_verdict": verdict, "reasons": reasons,
        "components": comps, "layout": grid["layout"], "angle_deg": grid["angle_deg"],
        "detected_count": len(boxes), "expected": {
            "strand_count": expected, "component_count": expected_count,
            "layout": expected_layout, "uncertain_threshold": thr,
        },
        "product": product_name,
    }


def render_v2(result: Dict, image: Image.Image) -> Image.Image:
    """Draw detected boxes with row/col, count, status, and a verdict banner."""
    vis = image.convert("RGB").copy()
    d = ImageDraw.Draw(vis)
    try:
        font = ImageFont.truetype("arialbd.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    colors = {"GOOD": "#2fd35c", "DEFECT": "#ff4538", "UNCERTAIN": "#ffc233"}
    for c in result["components"]:
        col = colors.get(c["status"], "#4aa3ff")
        d.rectangle(c["bbox"], outline=col, width=3)
        d.text((c["bbox"][0] + 3, c["bbox"][1] + 3),
               f"{c['position']} {c['count']} {c['status'][:1]}", fill=col, font=font)
    banner = f"PACKET {result['packet_verdict']} | layout {result['layout']} | " + "; ".join(result["reasons"])
    bar = Image.new("RGB", (vis.width, 34), (20, 20, 24))
    ImageDraw.Draw(bar).text((8, 8), banner[:120], fill="#eef1f4", font=font)
    out = Image.new("RGB", (vis.width, vis.height + 34))
    out.paste(bar, (0, 0)); out.paste(vis, (0, 34))
    return out
