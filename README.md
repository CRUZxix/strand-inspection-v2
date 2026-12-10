# Strand Inspection System

Local computer-vision inspection of strand components in a packet. Two pipelines
are available:

- **v1 (legacy, default on the live server):** yellow-belt HSV mask + fixed 5×2
  grid localiser → ResNet18 strand-count classifier → PASS/FAIL.
- **v2 (two-stage, generalised):** single-class YOLO26n detector → order-agnostic
  `assign_grid` → ResNet18 5-fold ensemble per component → PASS / FAIL / REVIEW.
  v2 is opt-in for `scripts/04_predict.py` and the Streamlit app; the live
  WebSocket server keeps v1 as its default.

The frozen test set is closed. All validation uses real val, out-of-fold CV and
saved outputs.

## v2 architecture

1. `configs/detector_infer.yaml`: YOLO26n, `imgsz=640`, `conf=0.45`, NMS `iou=0.5`.
2. `src/image_io.py::load_image` applies EXIF orientation **once**; every entry
   point uses it (app, script, server, both pipelines).
3. `src/pipeline.py`:
   - **Orientation (EXPERIMENTAL, OFF by default)**: stage 1 picks the axis
     {0,180} vs {90,270} from the median box aspect ratio (training prior 2.74),
     wide-box fraction and summed detector confidence — it does **not** use
     expected count/layout. Stage 2 (0 vs 180) was measured at only 52% on val
     and is therefore disabled by default. Instead, two non-rotating checks
     flag photos for REVIEW: `sideways_check` (axis signal, 100% on val) →
     "photo appears sideways: use rotate"; `upside_down_check` (crop 180-flip
     probability margin) → "photo may be upside-down". Normal phone photos are
     handled by EXIF (`load_image`); manual rotation buttons / `--rotate` remain
     available. Expected count/layout are optional extra evidence in strict mode.
   - `src/box_mapping.py::map_boxes_to_display` is the **single** function that
     maps detector boxes from the rotated/downscaled processing frame back to the
     displayed frame (all four rotations + resize).
   - `src/layout.py::assign_grid` infers `(row, col)` from box centres;
     `src/match_boxes.py` matches boxes to labels by `(row, col)`, never list order.
   - `src/dataset.py` / `src/preprocess.py` provide the `enh` crops for the
     classifier. Crops orientation is resolved per component (both 90° directions
     and the 180° flip are scored; the best is kept, low-confidence disagreement
     becomes UNCERTAIN).
   - Verdict: `FAIL` if any DEFECT; `REVIEW` if any UNCERTAIN, orientation
     ambiguous, implausible box geometry, or (strict mode) a count/layout mismatch;
     otherwise `PASS`.

## Product modes (`configs/products.yaml`)

| Mode | `expected_component_count` / `expected_layout` | Behaviour |
|---|---|---|
| `strict` (default, product `default`) | 10 / `5x2` | Any mismatch forces REVIEW. |
| `flexible` (product `flexible`) | `null` / `null` | Packet judged on found components; needs ≥ `min_components` (default 1) all GOOD above threshold; result carries warning `count not verified`, so it can never silently pass an unverified count. |

Both modes use `expected_strand_count: 4`, `uncertain_threshold: 0.70`,
`auto_orient: true`, `orientation_ambiguous_margin: 0.02` and the five classifier
checkpoints. The checkpoint list is configurable (`.pt` or `.onnx`) so the legacy
classifier can be swapped in without code changes.

## Commands

```powershell
# v1 (legacy default)
python scripts/04_predict.py "photo.jpg"

# v2 strict (default product)
python scripts/04_predict.py "photo.jpg" --pipeline v2 --mode strict

# v2 flexible, unknown layouts
python scripts/04_predict.py "photo.jpg" --pipeline v2 --product flexible --mode flexible

# manual rotation (CCW degrees) disables auto-orient
python scripts/04_predict.py "photo.jpg" --pipeline v2 --rotate 270

# Streamlit app: sidebar Pipeline toggle + strict/flexible selector + rotation buttons
python -m streamlit run app_local.py

# Live server (v1 default; opt in with env var or socket command)
$env:STRAND_PIPELINE = "v2"
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
# per connection: {"cmd":"pipeline","value":"v2"}
```

Expected output: `runs/predictions/<name>_result_v2.png` — photo with boxes drawn
in the displayed frame, inferred row/col and count, and a PASS/FAIL/REVIEW banner
with reasons. The structured result includes `boxes`, `components` (count,
confidence, status, orientation log), `layout`, `rotation_deg`, orientation scores
and margin, reasons and warnings.

## Models on a fresh clone

`.pt`/`.onnx` weights are git-ignored. Use:

```powershell
python scripts/package_models.py   # on the trained machine -> dist/strand_v2_models.zip
python scripts/fetch_models.py dist/strand_v2_models.zip   # or a URL; verifies SHA256
```

The zip contains the detector, five classifier fold models, configs and the v2
label/split files. It is not committed.

## Adding a new product

Add a key under `products:` in `configs/products.yaml` (copy `default` or
`flexible`), set `expected_strand_count`, `expected_component_count`,
`expected_layout`, `min_components` and the checkpoint list. Then pass
`--product <name>`. A genuinely new **component type** needs new labelled crops
and a retrained classifier; changing layout/count alone does not.

## Scope and limitations

- Validated on **real 5×2 packets only** (horizontal belts, 4 strands = GOOD).
  Other real layouts/counts are engineered for but not validated.
- Auto-orientation is experimental and OFF by default (measured full-choice
  accuracy 52% on val before a stage-2 bug fix; re-run pending). EXIF and manual
  rotation handle normal use; sideways/upside-down photos are flagged REVIEW.
  Safety on val: 0/36 rotated defective packets PASS (CI 0–0.0974).
- Defect classes are sparse after the label audit: count 1 = 8 crops, count 2 = 30,
  count 3 = 45; class 0 has no genuine examples and is excluded from training.
- FAR confidence intervals are wide (test ensemble 1/27, 95% CI 0.0009–0.1897);
  the frozen test set was viewed twice and is closed for further tuning.
- The 0.70 UNCERTAIN threshold was selected on the same OOF data used to evaluate
  it, so its FAR/review figures are optimistic.
- The classifier is sensitive to 180° flips (val 0.991 → 0.596); per-component
  orientation scoring mitigates this, but retraining with flip augmentation is a
  proposed experiment that has NOT been run.
- Good-packet REVIEW estimate ≈0.3182 is highly uncertain (12 good CV packets).
- v2 latency ≈0.7–1.1 s per photo on this CPU; the live server keeps v1 because
  v2 does not fit its per-frame budget.
- The live PWA and `src/live.py` have not been tested on a real phone or real video.
- The five `images/new_random_oreintations/` photos were used for debugging and
  are regression examples, not clean held-out evidence; no accuracy percentages
  are reported from them.

## Original v1 dataset and results

67 packets, 670 crops (`data_build/dataset.csv`, frozen packet splits in
`data_build/splits.json`). Final v1 model `runs/phase4/enh_final`: frozen-test
accuracy 0.936, defect recall 0.964, FAR 0.036 (including the later-corrected
count-0 crop). Scripts `01_make_crops.py` … `08_make_cert.py` and `src/localize.py`,
`src/infer.py`, `src/live.py`, `server/`, `web/` implement the legacy system.
`app.py` is a legacy OpenAI prototype and is untouched.
