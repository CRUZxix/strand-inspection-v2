"""Two-stage v2 packet inspection: detect -> map -> assign grid -> classify -> verdict.

All boxes live in the DISPLAYED frame (post load_image, post manual rotation).
Detector boxes are produced in a rotated/downscaled processing frame and mapped
back with the single src.box_mapping.map_boxes_to_display function.

Orientation is chosen WITHOUT using expected count/layout:
  stage 1 (axis): box aspect prior + summed detector confidence;
  stage 2 (0 vs 180 or 90 vs 270): classifier top-1 on oriented crops.
Expected count/layout are optional extra evidence when configured (strict mode).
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

from src.box_mapping import iou as box_iou
from src.box_mapping import map_boxes_to_display, rotated_size
from src.dataset import NUM_CLASSES, make_transform
from src.image_io import load_image
from src.layout import assign_grid
from src.preprocess import enhance_rgb

ROOT = Path(__file__).resolve().parents[1]
TF = make_transform(False, (160, 288))
# Prior from the 665 training crops (dataset_fixed_v2 boxes): median 2.738,
# p05 2.508, p95 3.255; 100% wide (>=1.5). Derived on TRAIN data only.
ASPECT_MEDIAN = 2.738
ASPECT_LO, ASPECT_HI = 2.508, 3.255
WIDE_FRAC_PRIOR = 1.0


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
    """ONNX checkpoint with the same probability interface."""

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
        nets.append(_OnnxNet(path) if path.suffix.lower() == ".onnx" else _TorchNet(path))
    return nets


@lru_cache(maxsize=4)
def _get_detector(weights: str):
    return YOLO(weights)


def _downscale(image: Image.Image, max_side: int = 1280) -> Image.Image:
    s = min(1.0, max_side / max(image.size))
    return image.resize((int(image.width * s), int(image.height * s)), Image.Resampling.BILINEAR) \
        if s < 1.0 else image


def _detect(det, image: Image.Image, cfg: Dict):
    res = det.predict(image, imgsz=int(cfg["imgsz"]), conf=float(cfg["conf"]),
                      iou=float(cfg["nms_iou"]),
                      agnostic_nms=bool(cfg.get("agnostic_nms", False)), verbose=False)[0]
    if not len(res.boxes):
        return [], []
    return ([tuple(map(float, b)) for b in res.boxes.xyxy.cpu().tolist()],
            [float(c) for c in res.boxes.conf.cpu().tolist()])


def canonicalise_crop(crop: Image.Image) -> Image.Image:
    """Rotate a tall crop 90 CCW so the component's long side is horizontal."""
    return crop.rotate(90, expand=True) if crop.height > crop.width else crop


def _image_for_rotation(display: Image.Image, deg: int, max_side: int = 1280):
    """Rotated processing image (downscaled once) for a candidate rotation."""
    rot = display.rotate(deg, expand=True) if deg else display
    return _downscale(rot, max_side)


def _aspect_score(boxes) -> float:
    if not boxes:
        return 0.0
    ars = [(b[2] - b[0]) / max(b[3] - b[1], 1e-6) for b in boxes]
    med = float(np.median(ars))
    dev = abs(np.log(med / ASPECT_MEDIAN)) / max(np.log(1.5), 1e-6)
    return float(np.clip(1.0 - dev, 0.0, 1.0))


def _wide_fraction(boxes) -> float:
    if not boxes:
        return 0.0
    return float(np.mean([(b[2] - b[0]) / max(b[3] - b[1], 1e-6) >= 1.5 for b in boxes]))


def _classify_variants(crop: Image.Image, nets, threshold: float, prefer_margin: float = 0.15) -> Dict:
    """Classify a crop, its 180 flip, and both 90 directions when tall.

    Returns the highest-confidence prediction plus all candidate log entries.
    """
    variants = [("0", crop), ("180", crop.rotate(180, expand=True))]
    if crop.height > crop.width:
        variants += [("90ccw", crop.rotate(90, expand=True)),
                     ("90cw", crop.rotate(-90, expand=True))]
    tensors = [TF(Image.fromarray(enhance_rgb(v))) for _, v in variants]
    x = torch.stack(tensors)
    all_nets = np.stack([n.probs(x) for n in nets])  # (Nnets, Nvariants, 6)
    probs = all_nets.mean(0)
    log = []
    for (name, _), pr in zip(variants, probs):
        pred = int(pr.argmax()); conf = float(pr[pred])
        log.append({"variant": name, "pred": pred, "confidence": round(conf, 4)})
    best_i = int(np.argmax([e["confidence"] for e in log]))
    # Prefer the unrotated variant unless another one is clearly better; this
    # avoids confidently-wrong flips on upright photos while still resolving
    # genuinely rotated/flipped components.
    if log[0]["confidence"] >= threshold and \
            log[best_i]["confidence"] - log[0]["confidence"] <= prefer_margin:
        best_i = 0
    best = log[best_i]
    votes = all_nets[:, best_i].argmax(1).tolist()
    agree = max(votes.count(v) for v in set(votes))
    ensemble_disagree = len(nets) >= 4 and agree < 4
    low_disagree = (len({e["pred"] for e in log}) > 1 and
                    sum(e["confidence"] < threshold for e in log) >= 2)
    return {"pred": best["pred"], "confidence": best["confidence"],
            "variant": best["variant"], "log": log, "low_disagree": low_disagree,
            "ensemble_votes": votes, "ensemble_agree": agree,
            "ensemble_disagree": bool(ensemble_disagree)}


def _orientation(image: Image.Image, det, nets, cfg, p) -> Tuple[int, List[Dict], float, bool]:
    """Two-stage orientation search, independent of expected count/layout."""
    thr = float(p["uncertain_threshold"])
    candidates = []
    for deg in (0, 90, 180, 270):
        proc = _image_for_rotation(image, deg)
        boxes, confs = _detect(det, proc, cfg)
        axis = (0.45 * min(1.0, sum(confs) / max(len(boxes), 1)) +
                0.35 * _aspect_score(boxes) +
                0.20 * _wide_fraction(boxes))
        rc = map_boxes_to_display(boxes, proc.size, deg, image.size)
        if rc:
            crops = []
            for b in rc:
                x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
                x2, y2 = min(image.width, int(b[2])), min(image.height, int(b[3]))
                crops.append(image.crop((x1, y1, x2, y2)) if x2 - x1 >= 8 and y2 - y1 >= 8
                             else image.crop((0, 0, 8, 8)))
            # Stage 2 must score the crop AS-IS. Using _classify_variants here
            # adds an internal 180 variant, making a photo and its 180 rotation
            # score identically -> 0 vs 180 becomes a coin flip.
            tensors = torch.stack([TF(Image.fromarray(enhance_rgb(c))) for c in crops])
            clf = float(np.mean([pr.max() for pr in np.stack([n.probs(tensors) for n in nets]).mean(0)]))
        else:
            clf = 0.0
        total = 0.5 * axis + 0.5 * clf
        candidates.append({"rotation_deg": deg, "axis": round(axis, 4),
                           "classifier": round(float(clf), 4), "total": round(float(total), 4),
                           "n_boxes": len(boxes)})
    axis_groups = [(0, 180), (90, 270)]
    best_axis = max(axis_groups, key=lambda g: max(c["total"] for c in candidates if c["rotation_deg"] in g))
    pair = [c for c in candidates if c["rotation_deg"] in best_axis]
    pair.sort(key=lambda c: (-c["total"], (0, 90, 180, 270).index(c["rotation_deg"])))
    chosen = pair[0]["rotation_deg"]
    margin = round(pair[0]["total"] - pair[1]["total"], 4)
    ambiguous = margin < float(p.get("orientation_ambiguous_margin", 0.02))
    return chosen, candidates, margin, ambiguous


def _sideways_check(boxes, p) -> bool:
    """Stage-1-only signal: most boxes tall means a sideways photo (no rotation)."""
    if not boxes:
        return False
    ars = [(b[2] - b[0]) / max(b[3] - b[1], 1e-6) for b in boxes]
    return float(np.mean([a < 1.0 for a in ars])) > 0.5


def _upside_down_check(crops, nets, p) -> bool:
    """Score crops as-is vs 180-flipped; flag REVIEW if flipped is clearly better.

    Margin is taken from config (calibrated once on val, reported), never from
    the five new-layout regression photos.
    """
    if not crops:
        return False
    margin_thr = float(p.get("upside_down_margin", 0.05))
    x = torch.stack([TF(Image.fromarray(enhance_rgb(c))) for c in crops])
    p0 = np.stack([n.probs(x) for n in nets]).mean(0)
    p1 = np.stack([n.probs(torch.stack([TF(Image.fromarray(enhance_rgb(c.rotate(180, expand=True))))
                                       for c in crops])) for n in nets]).mean(0)
    return float(p1.max(1).mean() - p0.max(1).mean()) > margin_thr


def _geometry_reasons(boxes, size, p) -> List[str]:
    """A5: implausible boxes force REVIEW."""
    out = []
    if not boxes:
        return ["no_components_detected"]
    W, H = size
    outside = sum(1 for b in boxes if b[0] < -0.05 * W or b[1] < -0.05 * H
                  or b[2] > 1.05 * W or b[3] > 1.05 * H)
    if outside / len(boxes) > 0.30:
        out.append("box_geometry_implausible: >30% boxes outside image")
    ars = [(b[2] - b[0]) / max(b[3] - b[1], 1e-6) for b in boxes]
    med = float(np.median(ars))
    if med < ASPECT_LO * 0.7 or med > ASPECT_HI * 1.4:
        out.append(f"box_geometry_implausible: median aspect {med:.2f} outside training range")
    dup = any(box_iou(a, b) > 0.5 for i, a in enumerate(boxes) for b in boxes[i + 1:])
    if dup:
        out.append("box_geometry_implausible: two boxes overlap heavily")
    return out


def inspect_packet_v2(image: Image.Image, product: Optional[Dict] = None,
                      product_name: str = "default") -> Dict:
    """Inspect one photo; returns boxes and verdicts in the displayed frame."""
    p = dict(product or load_product(product_name))
    det_cfg = yaml.safe_load((ROOT / p.get("detector_config", "configs/detector_infer.yaml")).read_text())
    det = _get_detector(str(ROOT / det_cfg["weights"]))
    nets = _load_nets(p["classifier_checkpoints"])
    display = load_image(image)  # idempotent
    rotation_deg, scores, margin, ambiguous = 0, [], 0.0, False
    if bool(p.get("auto_orient", True)):
        rotation_deg, scores, margin, ambiguous = _orientation(display, det, nets, det_cfg, p)
    proc = _image_for_rotation(display, rotation_deg)
    raw, confs = _detect(det, proc, det_cfg)
    boxes = map_boxes_to_display(raw, proc.size, rotation_deg, display.size)
    grid = assign_grid(boxes)
    reasons: List[str] = []
    if ambiguous:
        reasons.append("orientation ambiguous")
    if bool(p.get("sideways_check", True)) and _sideways_check(boxes, p):
        reasons.append("photo appears sideways: use rotate")
    upright_crops = []
    for b in boxes:
        x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
        x2, y2 = min(display.width, int(b[2])), min(display.height, int(b[3]))
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            upright_crops.append(display.crop((x1, y1, x2, y2)))
    if bool(p.get("upside_down_check", True)) and _upside_down_check(upright_crops, nets, p):
        reasons.append("photo may be upside-down")

    expected = int(p["expected_strand_count"])
    thr = float(p["uncertain_threshold"])
    comps: List[Dict] = []
    for a, b in zip(grid["assignments"], boxes):
        x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
        x2, y2 = min(display.width, int(b[2])), min(display.height, int(b[3]))
        crop = display.crop((x1, y1, x2, y2)) if x2 - x1 >= 8 and y2 - y1 >= 8 \
            else display.crop((0, 0, 8, 8))
        c = _classify_variants(crop, nets, thr, float(p.get("orientation_prefer_margin", 0.15)))
        status = "UNCERTAIN" if (c["confidence"] < thr or c["low_disagree"]
                                 or c["ensemble_disagree"]) else \
            ("GOOD" if c["pred"] == expected else "DEFECT")
        comps.append({"index": int(a["index"]), "bbox": [float(v) for v in b],
                      "row": int(a["row"]), "col": int(a["col"]), "position": a["position"],
                      "count": c["pred"], "confidence": round(c["confidence"], 4),
                      "status": status, "variant": c["variant"], "variants": c["log"],
                      "box_confidence": None, "detector_confidence": None})
    for i, cf in enumerate(confs):
        if i < len(comps):
            comps[i]["box_confidence"] = round(cf, 4)
            comps[i]["detector_confidence"] = round(cf, 4)
    comps.sort(key=lambda c: (c["row"], c["col"]))
    reasons += _geometry_reasons(boxes, display.size, p)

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
        if "UNCERTAIN" in statuses and "uncertain_component" not in reasons:
            reasons.append("uncertain_component")
    else:
        verdict = "PASS"

    warnings = []
    if p.get("mode") == "flexible":
        if not comps or len(comps) < int(p.get("min_components", 1)):
            verdict = "REVIEW"
            reasons.append("too_few_components")
        if verdict == "PASS":
            warnings.append("count not verified")
    return {
        "packet_verdict": verdict, "reasons": reasons, "warnings": warnings,
        "components": comps, "boxes": [list(map(float, b)) for b in boxes],
        "raw_boxes_detector_frame": [list(map(float, b)) for b in raw],
        "processing_size": list(proc.size), "display_size": list(display.size),
        "layout": grid["layout"], "angle_deg": grid["angle_deg"],
        "rotation_deg": rotation_deg, "orientation_scores": scores,
        "orientation_margin": margin, "orientation_ambiguous": ambiguous,
        "detected_count": len(boxes),
        "expected": {"strand_count": expected, "component_count": expected_count,
                     "layout": expected_layout, "uncertain_threshold": thr},
        "product": product_name, "mode": p.get("mode", "strict"),
    }


def render_v2(result: Dict, image: Image.Image) -> Image.Image:
    """Draw displayed-frame boxes and the verdict banner."""
    vis = load_image(image).copy()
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
    banner = (f"PACKET {result['packet_verdict']} | layout {result['layout']} | "
              f"rot {result['rotation_deg']} | " + "; ".join(result["reasons"] + result["warnings"]))
    bar = Image.new("RGB", (vis.width, 34), (20, 20, 24))
    ImageDraw.Draw(bar).text((8, 8), banner[:120], fill="#eef1f4", font=font)
    out = Image.new("RGB", (vis.width, vis.height + 34))
    out.paste(bar, (0, 0)); out.paste(vis, (0, 34))
    return out
