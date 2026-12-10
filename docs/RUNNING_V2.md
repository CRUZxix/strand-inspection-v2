# Running the two-stage v2 pipeline

The legacy v1 pipeline (fixed 5×2 grid + old classifier) stays the default on
the live server. v2 is opt-in behind flags for the app and script. Test data is
closed — do not evaluate on it again.

v2 uses two product modes: `strict` (expected count 10 / layout 5x2; any mismatch
→ REVIEW) and `flexible` (both null; judge found components only, with warning
`count not verified`). Boxes are mapped back to the displayed frame by the single
`src/box_mapping.map_boxes_to_display`.

**Auto-orientation is EXPERIMENTAL and OFF by default.** EXIF handles normal
phone photos (`load_image` applies it once); use the manual rotation controls or
`--rotate` for genuinely rotated images. Two non-rotating checks flag REVIEW:
`sideways_check` → "photo appears sideways: use rotate" and `upside_down_check`
→ "photo may be upside-down". Measured on real val: axis stage 100% (176/176),
full auto rotation choice 52% before the stage-2 bug fix (re-run pending).

## Single-photo inspection

```powershell
# v1 (default, unchanged)
python scripts/04_predict.py "path\to\photo.jpg"

# v2: YOLO detector -> inferred grid -> v2 classifier
python scripts/04_predict.py "path\to\photo.jpg" --pipeline v2
python scripts/04_predict.py "path\to\photo.jpg" --pipeline v2 --product default --open
python scripts/04_predict.py "path\to\photo.jpg" --pipeline v2 --mode strict
python scripts/04_predict.py "path\to\photo.jpg" --pipeline v2 --product flexible --mode flexible
python scripts/04_predict.py "path\to\photo.jpg" --pipeline v2 --rotate 90   # CCW degrees
```

Outputs go to `runs/predictions/<name>_result_v2.png` with detected boxes,
inferred `(row, col)`, predicted count and per-component status.

## Streamlit app toggle

```powershell
python -m streamlit run app_local.py
```

In the sidebar choose **Pipeline: v1 (legacy 5x2)** or **v2 (detector + layout)**,
and for v2 the **Product mode: strict / flexible** selector (default strict).
v1 is selected by default; v2 uses `inspect_packet_v2()` and renders the inferred
grid instead of the fixed 5×2 matrix. For the selected file, buttons
**↶ 90 left / 90 right ↷ / 180 / Reset** rotate the photo before detection,
cropping, display and rendering; the rotation is remembered per file. A manual
rotation disables auto-orientation. Photos are loaded through the shared
`src/image_io.load_image()` helper, which applies EXIF orientation exactly once.

## Server flag

```powershell
$env:STRAND_PIPELINE = "v2"
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
```

`GET /health` reports `"pipeline": "v2"`. Per connection, send a WebSocket text
message to switch without restarting:

```json
{"cmd":"pipeline","value":"v2"}
```

`{"cmd":"snapshot"}` then returns the v2 verdict and box list for the next frame.
Without the flag the server behaves exactly as before (v1).

## Config files

`configs/detector_infer.yaml` — detector inference settings selected on val:

| Field | Meaning | Default |
|---|---|---|
| `weights` | detector checkpoint | `runs/detector/v2_n_final/best.pt` |
| `imgsz` | inference size | 640 |
| `conf` | confidence threshold | 0.45 |
| `nms_iou` | NMS IoU | 0.5 |
| `agnostic_nms` | class-agnostic NMS | false |
| `use_containment` / `containment_thr` | optional containment suppression | false / 0.70 |

`configs/products.yaml` — `products.<name>`:

| Field | Meaning |
|---|---|
| `expected_strand_count` | count that marks a component GOOD (4) |
| `expected_component_count` | expected boxes; mismatch forces REVIEW (10; `null` disables) |
| `expected_layout` | inferred layout string; mismatch forces REVIEW (`"5x2"`; `null` disables) |
| `uncertain_threshold` | max-softmax cutoff for UNCERTAIN (0.70 — **optimistic**, chosen on the same OOF data used to evaluate it) |
| `auto_orient` | experimental 0/90/180/270 search; **false by default** (0-vs-180 unreliable on val) |
| `orientation_ambiguous_margin` | REVIEW if the top two orientation scores are within this margin (0.02) |
| `sideways_check` | REVIEW "photo appears sideways: use rotate" when most boxes are tall (default true) |
| `upside_down_check` / `upside_down_margin` | REVIEW "photo may be upside-down" if 180-flipped crops score higher by this margin (0.05) |
| `flip_average` | optional TTA over 180° flips (default false; see limitations) |
| `detector_config` | path to the detector config above |
| `classifier_checkpoints` | list of `.pt` or `.onnx` checkpoints; mean softmax ensemble |

Verdict rules: `FAIL` if any DEFECT; `REVIEW` if any UNCERTAIN or a count/layout
mismatch; otherwise `PASS`. A missed detection can never look like a pass.

## Adding a new product

Add a new key under `products:` in `configs/products.yaml`, e.g.:

```yaml
products:
  six_by_two:
    expected_strand_count: 4
    expected_component_count: 12
    expected_layout: "6x2"
    uncertain_threshold: 0.70
    detector_config: configs/detector_infer.yaml
    classifier_checkpoints:
      - runs/phase4/enh_v2_val0/model.pt
      # ... 4 more fold models
```

Then run `python scripts/04_predict.py photo.jpg --pipeline v2 --product six_by_two`.

A genuinely new *component type* (not just a new layout/count) needs new labelled
crops and a retrained classifier — the model does not recognise new part types.
To compare with the old classifier, set `classifier_checkpoints` to
`[runs/phase4/enh_final/model.pt]`.

## Models on a fresh clone

Weights are git-ignored. On the trained machine:

```powershell
python scripts/package_models.py     # -> dist/strand_v2_models.zip (not committed)
```

On a fresh clone:

```powershell
python scripts/fetch_models.py dist/strand_v2_models.zip     # or a URL
python scripts/fetch_models.py dist/strand_v2_models.zip --force
```

Every file is SHA256-verified against `manifest.json` before installation.

## Known limitations and what is unverified

- Validated only on real **5×2** packets; other real layouts/counts unverified.
- Defect classes are sparse after the label audit: count 1 = 8 crops, count 2 = 30,
  count 3 = 45; per-class recall is noisy. Class 0 has no genuine examples and is
  excluded from training; missing components are handled by the count check.
- FAR confidence intervals are wide (test ensemble 1/27, 95% CI 0.0009–0.1897);
  the small test set cannot distinguish models.
- The 0.70 threshold was chosen on the same OOF data used for evaluation, so its
  FAR/review numbers are optimistic.
- INT8 matched fp32 FAR/recall/FRR on OOF (argmax agreement 0.9946, max prob
  difference 0.0784) but was slower than torch for the ensemble; torch is default.
- Good-packet REVIEW-or-FAIL estimate ≈0.3182 (classifier 3/12 CV, detector 1/11
  val) is highly uncertain; low-prevalence production may send many good packets
  to REVIEW.
- Optimised v2 latency is 0.69 s (single) / 1.06 s (ensemble) per packet on this
  CPU — not suitable for the live server's per-frame budget; use offline/snapshot.
- The classifier is sensitive to 180° flips (upright accuracy 0.991 drops to
  0.596 on flipped crops); proposed fix is adding random rotations/flips to
  training augmentation (not done — needs approval). `flip_average` TTA helps
  flipped crops but lowers upright accuracy.
- The 0/90/180/270 auto-orientation was checked on 5 real VAL photos: chosen
  rotation was correct in all 20 cases, but 16/20 were flagged "orientation
  ambiguous" because the top-two score gap was tiny.
- The earlier `rotate_90` stress result was on augmented test data generated by
  the training code and was optimistic; prefer the editor-style val check.
- The live PWA and `src/live.py` have not been tested on a real phone or real video.
- Real-photo generalisation to new layouts and lighting is unverified; earlier
  rotation/partial-crop/yellow-table results were synthetic stress tests.
