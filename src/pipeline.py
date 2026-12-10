"""Phase 5: generalised two-stage packet inspection (v2).

Detector -> order-agnostic (row, col) assignment -> per-crop strand-count
classifier -> per-component and packet verdict. The fixed 5x2 grid localiser is
NOT used here; it remains available as the v1 fallback in src/infer.py.

A missed detection can never look like a pass: a component-count or layout
mismatch, or any UNCERTAIN component, forces REVIEW. Any DEFECT forces FAIL.
"""
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from torchvision import models
from ultralytics import YOLO

from src.dataset import NUM_CLASSES, make_transform
from src.image_io import load_image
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


def canonicalise_crop(crop: Image.Image) -> Image.Image:
    """Rotate a tall crop 90° CCW so the component's long side is horizontal.

    Training crops show components at roughly 2:1 (wider than tall). A crop whose
    height exceeds its width was cut from a sideways photo/component.
    """
    return crop.rotate(90, expand=True) if crop.height > crop.width else crop


@lru_cache(maxsize=4)
def _get_detector(weights: str):
    """Load the YOLO detector once per weights path."""
    return YOLO(weights)


def _downscale(image: Image.Image, max_side: int = 1280) -> Image.Image:
    """Downscale once for fast orientation search / detection."""
    s = min(1.0, max_side / max(image.size))
    return image.resize((int(image.width * s), int(image.height * s)), Image.Resampling.BILINEAR) \
        if s < 1.0 else image


def _detect(det, image: Image.Image, cfg: Dict) -> Tuple[List[Tuple[float, float, float, float]], List[float]]:
    """Run the detector on one image; return xyxy boxes and confidences."""
    res = det.predict(image, imgsz=int(cfg["imgsz"]), conf=float(cfg["conf"]),
                      iou=float(cfg["nms_iou"]),
                      agnostic_nms=bool(cfg.get("agnostic_nms", False)), verbose=False)[0]
    if not len(res.boxes):
        return [], []
    return ([tuple(map(float, b)) for b in res.boxes.xyxy.cpu().tolist()],
            [float(c) for c in res.boxes.conf.cpu().tolist()])


def _orientation_scores(boxes, confs, grid, expected_count, expected_layout) -> Dict[str, float]:
    """Score one candidate rotation: confidence, count closeness, layout agreement."""
    n_expected = max(int(expected_count), 1) if expected_count is not None else 0
    conf_score = min(1.0, sum(confs) / n_expected) if n_expected else 1.0
    count_score = (1.0 - abs(len(boxes) - n_expected) / n_expected) if n_expected else 1.0
    count_score = max(0.0, count_score)
    layout_score = 1.0 if (not expected_layout or grid["layout"] == str(expected_layout)) else 0.0
    return {
        "conf": round(conf_score, 4), "count": round(count_score, 4),
        "layout": round(layout_score, 4),
        "total": round(0.5 * conf_score + 0.3 * count_score + 0.2 * layout_score, 4),
    }


def _auto_orient(image: Image.Image, det, cfg: Dict, p: Dict
                 ) -> Tuple[Image.Image, int, List[Dict], bool]:
    """Pick the rotation (0/90/180/270 CCW) with the best detector-based score."""
    small = _downscale(image)
    out = []
    for deg in (0, 90, 180, 270):
        rotated = small.rotate(deg, expand=True) if deg else small
        boxes, confs = _detect(det, rotated, cfg)
        scores = _orientation_scores(boxes, confs, assign_grid(boxes),
                                     p.get("expected_component_count"), p.get("expected_layout"))
        out.append({"rotation_deg": deg, **scores})
    best = min(out, key=lambda r: (-r["total"], (0, 90, 180, 270).index(r["rotation_deg"])))
    second = sorted(out, key=lambda r: (-r["total"], (0, 90, 180, 270).index(r["rotation_deg"])))[1]
    ambiguous = (best["total"] - second["total"]) < float(p.get("orientation_ambiguous_margin", 0.02))
    deg = int(best["rotation_deg"])
    return (image.rotate(deg, expand=True) if deg else image), deg, out, ambiguous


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
    det = _get_detector(str(ROOT / det_cfg["weights"]))
    img = load_image(image)  # idempotent: no double EXIF transpose
    rotation_deg, orientation_scores, ambiguous = 0, [], False
    if bool(p.get("auto_orient", True)):
        img, rotation_deg, orientation_scores, ambiguous = _auto_orient(img, det, det_cfg, p)
    boxes, confs = _detect(det, img, det_cfg)
    grid = assign_grid(boxes)
    assignments = grid["assignments"]

    nets = _load_nets(p["classifier_checkpoints"])
    expected = int(p["expected_strand_count"])
    thr = float(p["uncertain_threshold"])
    reasons: List[str] = []

    comps: List[Dict] = []
    if assignments:
        def crop_tensor(a):
            c = canonicalise_crop(_crop_image(img, a["bbox"]))
            return TF(Image.fromarray(make_variants(c)["enh"]))

        xs = torch.stack([crop_tensor(a) for a in assignments])
        probs = np.stack([n.probs(xs) for n in nets]).mean(0)
        if bool(p.get("flip_average", False)):
            xs_flip = torch.stack([TF(Image.fromarray(make_variants(
                _crop_image(img, a["bbox"]).rotate(180, expand=True))["enh"])) for a in assignments])
            probs_flip = np.stack([n.probs(xs_flip) for n in nets]).mean(0)
            probs = (probs + probs_flip) / 2.0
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
    if ambiguous:
        reasons.append("orientation ambiguous")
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
        "rotation_deg": rotation_deg, "orientation_scores": orientation_scores,
        "orientation_ambiguous": ambiguous,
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
