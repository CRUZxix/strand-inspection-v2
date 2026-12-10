# Project progress — two-stage strand inspection (takeover notes)

This file is the resume point. Update it after every phase. **Never use the frozen
test packets for training, augmentation sources, synthetic sources, model
selection or tuning.** Test was evaluated once at conf=0.45 / default NMS and
viewed; from now on tune ONLY on real val. Final test evaluation comes once, at
the end of Phase 2b, labelled "tuned on val, second look at test".

## Audit status (verified 2026-12-09, before any new work)

Repo state: branch `main`, up to date with origin. No commits beyond
`a4fab34 Expand limitations section in README`. All Phase-1/2/3 files are
**untracked** (plus a modified `.gitignore`). `configs/` does not exist yet.

- `.gitignore` modified: ignores `data_build/yolo*/` and `*.pt` except
  `runs/phase4/enh_final/model.pt`. NOTE: `runs/detector/best_v1.pt`, `best.pt`,
  `yolo26n.pt`, `yolo26s.pt` are on disk but git-ignored — preserve them.
- Environment: `.venv\Scripts\python.exe`, torch 2.14.1+cpu, ultralytics 8.4.190,
  pandas 3.1.0. Both `yolo26n.pt` and `yolo26s.pt` are in the repo root.

### Verified numbers
- `splits.json`: 67 packets, folds {0:11, 1:11, 2:11, 3:11, 4:11, 5:12}.
  Test = fold 0 (11 packets). YOLO val = fold 1 (11), train = folds 2-5 (45).
- `dataset.csv` untouched: 670 rows, strand_count {0:10,1:10,2:30,3:45,4:500,5:75}.
- `dataset_fixed.csv`: 665 rows, {0:5,1:10,2:30,3:45,4:500,5:75}, 555 cv / 110 test.
  Remaining count-0 crops: 110712_36FC R1C2, 110735_C425 R2C2, 110846_420C R5C2,
  110908_87B1 R5C1 (all cv), 111055_88F7 R1C1 (test). Review image exists.
  NEW FINDING (2026-12-09, image-only audit): `5_nonempty_count0_crops.jpg`
  showed these 5 crops contain visible strands; zoomed crops extracted directly
  from the YOLO images at the dataset_fixed bboxes confirm all 5 show the
  standard 4-loop component (outer rim + 3 inner). All are labelled
  `strand_count=0, defect_type=strand_count_0, is_defect=1` in BOTH CSVs.
  Proposed count = 4 for all 5; FROZEN TEST crop 111055_88F7 R1C1 included.
  Do NOT edit dataset.csv or apply any correction until user confirms.

### Image-only label audit (requested by user 2026-12-09)
- Renderer: `scripts/15_render_label_audit.py`; outputs in `data_build/label_audit/`:
  5 packet overviews (boxes + 5x2 crop table), contact sheets for ALL label
  1/2/3/5 crops, one 50-crop label-4 sample (seed 0), zoomed candidates.
- CRITICAL: `data_build/crops/*.png` are STALE for the 8 re-boxed packets (they
  show the old grid boxes). `dataset_fixed.csv` bboxes DO match the promoted
  YOLO labels (best-IoU 1.000 for all 8). All audit tiles were therefore
  rebuilt directly from `data_build/yolo/images/<split>/<packet>.jpg` at the
  dataset_fixed bboxes. Phase 4 MUST regenerate crops/processed from the
  corrected bboxes before training — the current processed/enh crops are stale
  for those 8 packets.
- Counting convention confirmed from grouped sheets: label = number of nested
  loops visible (outer rim included): 1 = rim only, 4 = rim + 3 inner V arcs.
- USER DECISIONS 2026-12-09: 7 corrections APPROVED (incl. frozen-test 88F7 R1C1),
  2 REJECTED as uncertain (124916_6A5E R3C1 keep 3; 130738_FF0E R1C1 keep 2).
  `label_corrections_proposed.csv` now has a `status` column: approved=7,
  rejected_uncertain=2. Strand-count definition confirmed: nested loops, outer rim
  included.
- Phase 4 step 1 DONE: `scripts/17_build_v2_dataset.py` wrote
  `data_build/dataset_fixed_v2.csv` (665 rows, distribution {1:8,2:30,3:45,4:507,5:75},
  label_uncertain=2, class 0 absent), rebuilt all 665 crops in `data_build/crops_v2/`
  and `processed_v2/{enh,cs3}` from corrected YOLO bboxes. Splits/cv_fold asserted
  unchanged vs splits.json.
  Per-correction review images (target + current/proposed references, frozen-test
  first) rendered by `scripts/16_render_correction_reviews.py` into
  `data_build/label_audit/corrections_review/`, overview at
  `data_build/label_audit/corrections_overview.jpg`.
  Per-class visual inconsistency counts (215 crops examined):
  0: 5/5, 1: 2/10, 2: 1/30, 3: 1/45, 4: 0/50 (sample only), 5: 0/75.
  Only ONE proposal is in the frozen test set: 111055_88F7 R1C1 (0 -> 4).
  No proposal uses model outputs; all decisions were made by eye on images.
- YOLO labels: train 45 packets (4 with 9 boxes), val 11 (1 with 9), test 11
  (all 10). Total 665 boxes; 0 flagged boxes in `data_build/yolo_review/summary.json`.
  Original pseudo-labels in `labels_pseudo_backup/`, promoted in `labels_proposed/`.
- `data_build/yolo_review/per_belt_diff/` holds 35 review images (step-4 comparison).
  Re-verified 2026-12-09: 35 packets have min IoU < 0.85. NOTE: the brief's mean
  IoU 0.8947 is method-dependent and was NOT reproduced: index/nearest-centre
  matching gives 0.8609 (665 boxes), assign_grid (row,col) matching gives 0.7011
  (578 boxes). Treat "35 packets" as the robust number; do not quote 0.8947
  without the original matching code. Visual check: current blue boxes generally
  look tighter/better centred than per-belt green boxes (preliminary: keep current
  labels; confirm with user at Phase 2b-c).
- Detector v1 (`runs/detector/metrics.json`, best_v1.pt = best.pt, imgsz=512, 20ep):
  val mAP50 0.9797 / mAP50-95 0.4727; test mAP50 0.9072 / mAP50-95 0.4812;
  exact-count 4/11 at conf=0.25. Stress (augmented test, optimistic only):
  rotate20 recall 0.964, rotate90 0.946, partial_crop 0.946, yellow_bg 0.891.
- Val sweep (v1, `val_diag_v1/sweep_val.json`): conf=0.45, iou 0.3-0.6 tied at
  exact 0.8182 (9/11), F1 0.9815, P 0.9907, R 0.9725, mean IoU 0.7528,
  median centre offset 0.1299 * box min-dim. Selected: conf=0.45, iou=0.5.
- Test at conf=0.45, default NMS (iou 0.7), already viewed: exact 6/11 (0.545),
  recall 0.909. Do NOT re-tune on this.

### RESOLVED: unfinished detector training
`runs/detector/v2_n/` is a **partial run** (started ~18:15, killed ~18:22 on
08-12-2026): args.yaml = yolo26n, imgsz=640, epochs=60, patience=15, seed=42;
`results.csv` has only epochs 1-10 (~40 s/epoch); `train_run/weights/best.pt` and
`last.pt` exist but there is **no** `v2_n/best.pt`, no `v2_n/metrics.json`, no
evaluation/curves/ONNX. The "Canceled" and "currently running" log entries were
both describing this run at different times. Treat as unfinished; do not use its
weights. `best_v1.pt` is intact and must stay untouched.

### Smoke test (Phase 0 requirement) — PASSED
Run: `python scripts/12_train_detector.py --epochs 1 --imgsz 320 --val-only --out runs/detector/smoke_test`
Log: `runs/detector/smoke_test.log`. End-to-end OK: 180-image mix built, 1 epoch
(26.4 s), val eval (mAP50 0.7024 at 1 epoch), exact-count eval, ONNX export,
`metrics.json` written. `real_test: null` confirms `--val-only` never touches test.
The script still works after the previous agent's last edits.

## Phase status

| Phase | Status | Notes |
|---|---|---|
| 0 Audit | DONE | all brief claims verified; see above |
| 1 Detector dataset | DONE | 665 boxes, 0 flagged, 5 nine-box packets |
| 2 Detector v1 | DONE | best_v1.pt, metrics.json, val/test evaluated once |
| 2 Detector v2 (imgsz 640) | PARTIAL -> redo | 10/60 epochs, killed; ignore weights |
| 3 Layout sorting | DONE | 9/9 unit tests pass (re-run 2026-12-09: OK) |
| 4 Step-4 label comparison | DONE, decision pending | 35 review images in per_belt_diff/; recommendation: keep current labels |
| Image-only label audit | DONE | 9 proposals in label_corrections_proposed.csv (NOT applied); stale crop PNGs found |
| 2b Finish detector | DONE (checkpoint) | n detector chosen; conf .45/iou .5; one test eval done (exact 9/11, mAP50-95 .658); no test tuning |
| 4 Classifier retrain | DONE (checkpoint) | CV .9675/.9046/.9300/.0700; final model + ONNX; 3-way comparison; e2e val 106/106 crops; learning curve done. STOP for user. |
| 5 Product config/verdict | DONE | configs/products.yaml + src/pipeline.py; v2 smoke OK |
| 6 Integration | DONE | 04_predict --pipeline v2, app_local toggle, server flag; v1 default; README updated |
| 7 Generalisation test | NOT STARTED | real new-layout generalisation unverified |

## Next actions (in order)
1. Smoke-test `12_train_detector.py` (1 epoch, `--val-only`, separate out dir). — DONE
2. Phase 2b-a (DONE for n): yolo26n imgsz=640 60ep patience=15 `--val-only` ->
   `runs/detector/v2_n_final/` (log `runs/detector/v2_n_final.log`). Estimate ~40
   min; ACTUAL 2521.7 s / 60 epochs, no early stop. Val mAP50 0.995, mAP50-95
   0.5961, P 0.9993, R 0.9908, exact-count 9/11 at conf .25 (v1 was 4/11).
   TEST UNTOUCHED (`real_test: null`). USER DECISION (2026-12-09): keep n as the
   detector; yolo26s run was stopped at epoch 6 by user request; partial log kept
   at `runs/detector/v2_s_final.log`. yolo26s remains an OPTIONAL FUTURE EXPERIMENT.
3. Phase 2b-b (DONE for n): `12c_eval_detector_val.py --sweep --imgsz 640` ->
   `runs/detector/v2_n_final/sweep.log` + `val_diag/sweep_val.json`. conf=0.45 with
   iou 0.3/0.4/0.5 all tie: exact 10/11 (0.9091), F1 0.9954, P 1.0, R 0.9908.
   Chosen conf=0.45, iou=0.5, agn=False, containment=False ->
   `configs/detector_infer.yaml`. `scripts/12d_eval_detector_final.py` prepared for d.
4. Phase 2b-c (DECIDED 2026-12-09): user confirmed KEEP the current boxes — NO
   per-belt replacement. Shown `per_belt_diff/` images.
   RECOMMENDATION WAS: KEEP the current labels. Visual examples checked:
   `test_PKT_20261027_110358_7217_diff.jpg`, `val_PKT_20261027_110846_420C_diff.jpg`,
   `test_PKT_20261027_125324_7337_diff.jpg`, `train_PKT_20261027_110908_87B1_diff.jpg`:
   green per-belt boxes are visibly larger/looser (often covering background or
   the empty right slot) while the blue current boxes sit tightly on components.
   The v2 detector raised val mAP50-95 from 0.4727 (v1) to 0.5961 with the SAME
   current labels, so low tightness was not evidence of bad GT. Only 35/67 packets
   have min IoU < 0.85, and the mean-IoU figure in the brief is method-dependent.
   If user says replace -> relabel, retrain, redo b (and re-do the val sweep).
3b. USER QUESTION ANSWERED (2026-12-09): the missed val box on 110846_420C is
   label index 7 = **R3C2** (YOLO labels are COLUMN-major: C1 rows1-5 = idx0-4,
   C2 rows1-5 = idx5-9). It is NOT R5C2. At conf=0.25, NMS iou=0.7 the detector
   produced a box on that component with confidence **0.7433** but IoU 0.487
   with the GT (just below the 0.5 match threshold); a second box conf 0.7213
   (IoU 0.377) is matched to R4C2 instead. R5C2 (the count-0-labelled position)
   IS detected: conf 0.7467, IoU 0.582 (matched). Visual: R3C2 is a normal
   4-strand component with no glare and not at the frame edge; the tight 5x2
   grid makes adjacent components overlap, so the predicted box sits between
   R3C2 and R4C2. Diagnostic images:
   runs/detector/v2_n_final/val_diag/110846_420C_missed_box.jpg and
   110846_420C_R3C2_crop.png. No boxes/labels changed.
5. Phase 2b-d (DONE): ONE final test eval, `scripts/12d_eval_detector_final.py`
   -> `runs/detector/final_eval.json` + `final_eval.log`. **TUNED ON VAL, SECOND
   LOOK AT TEST** — no changes made or to be made based on it. Aggregates only:
   val exact 0.9091 (10/11), precision 1.0, recall 0.9908, mAP50-95 0.5961,
   extra=0, missed=1. test exact 0.8182 (9/11), precision 0.9727, recall 0.9727,
   mAP50-95 0.6579, extra=3, missed=3 (11 packets, 110 GT boxes, tp=107).
6. Phase 2b-e: DONE — checkpoint reported to user. STOPPED for user confirmation
   before Phase 4; awaiting the 9 label corrections and the Phase 4 amendments.

### Phase 4 CV results (5 folds, enh_v2_val0..4, 15 epochs)
- Main (uncertain excluded): accuracy 0.9675, macro-F1 0.9046, defect recall
  0.9300, FAR 0.0700, false-rejection 0.0068. Per-class recall / sample counts:
  class1 0.833 (6), class2 0.917 (24), class3 0.833 (36), class4 0.993 (424),
  class5 0.905 (63); class0 absent (0 examples).
- With uncertain INCLUDED in eval: accuracy 0.9642, macro-F1 0.8958, defect
  recall 0.9231, FAR 0.0769. The difference only appears in fold 4, which holds
  the 2 uncertain crops.
- Old `enh` CV (README): accuracy 0.936, macro-F1 0.726, defect recall 0.922,
  FAR 0.078. Saved: runs/phase4/det_final/cv_summary.json.

### Phase 4 results so far (2026-12-09)
- Final model: trained on all CV folds (`--source gt_jitter`, 15 ep), one test eval:
  acc 0.9545, macro-F1 0.8879, defect recall 0.8889, FAR 0.1111, FRR 0.0
  (`runs/phase4/det_final/metrics.json`). ONNX fp32 + INT8 exported to
  `runs/phase4/det_final/` with CV parity: fp32 argmax agreement 1.0, INT8 0.995.
  `runs/phase4/enh_final` untouched.
- Three-way frozen-test comparison (`runs/phase4/classifier_comparison.json`),
  full test with all labels:
  old + original labels: acc 0.9364, F1 0.6797, defect recall 0.9643, FAR 0.0357
  (reproduces README 0.936/0.036; the FAR is the mislabelled count-0 crop).
  old + corrected labels: acc 0.9455, F1 0.9157, defect recall 1.0, FAR 0.0.
  new + corrected labels: acc 0.9636, F1 0.8927, defect recall 0.963, FAR 0.037.
  Without 110245: 0.9400 / 0.9600; without corrected 88F7 crop: 0.9450 / 0.9633;
  without both: 0.9394 / 0.9596 (old/new respectively).
- Learning curve (val fold 0, `runs/phase4/det_final/learning_curve.json`):
  25% (11 pkts) acc 0.7798 / F1 0.5776 / defect recall 0.6538 / FAR 0.3462;
  50% (22) 0.9174 / 0.8032 / 0.6538 / 0.3462;
  75% (34) 0.9908 / 0.9901 / 0.9615 / 0.0385;
  100% (44) 0.9908 / 0.9111 / 1.0000 / 0.0000. The 75%/100% F1 difference is
  small-fold noise (class 2 vs class 5 recall), not a training-data effect.
  The 100% run is the same seed as CV fold 0 and overwrote that identical model.
### Post-checkpoint reconciliation (user request, test now CLOSED — no new test eval)
- Two frozen-test numbers are DIFFERENT MODELS, not a contradiction:
  (i) `runs/phase4/det_final/metrics.json`: single model, LAST epoch of the all-CV
  training, 5-class head (class 0 absent), v2 crops/labels, all 110 test crops →
  acc 0.9545, FAR 3/27=0.1111, recall 24/27=0.8889, FRR 0/83=0.
  (ii) `classifier_comparison.json` new_model_corrected_labels: ENSEMBLE (mean
  softmax) of the 5 best-epoch fold models, same v2 crops/labels, same 110 crops →
  acc 0.9636, FAR 1/27=0.0370, recall 26/27=0.9630, FRR 0/83=0.
  Both use torch .pt checkpoints; ONNX was only exported, not evaluated. Crop source,
  label file and excluded crops are identical. The earlier claim of "4 genuine
  defects passed as GOOD" was WRONG: it is 3 for the single final model and 1 for
  the ensemble. Saved: runs/phase4/test_reconciliation.json.
- End-to-end val 106/106 used the 5-fold ensemble (4 models trained on fold 0 =>
  leakage). Honest fold-0-only model: `runs/phase4/end_to_end_val_fold0.json`:
  10/11 exact count, 1 mismatch (110846_420C), 105/106 crops correct (0.9906).
- Detailed defect/good counts/FRR for all three ways and exclusions:
  runs/phase4/test_reconciliation.json.
- OOF predictions (555 CV crops, each scored by its held-out fold model):
  runs/phase4/det_final/oof_predictions.csv. Threshold analysis
  (`threshold_analysis.json`): conf 0.70 selected (lowest FAR with <=10% crop
  review). **Optimistic: selected on the same OOF data used for evaluation.**
  FAR 5/129=0.0388, defect recall 124/129=0.9612, review 33/553=0.0597,
  FRR 9/424=0.0212. Margin thresholds are much less efficient (need ~0.40 margin
  for the same FAR). Good val packets sent to REVIEW at 0.70: 0/2 (only 2 good
  packets in val — weak estimate).
- Clopper-Pearson 95% CIs: CV OOF FAR 5/129 (0.0127,0.0881), recall 124/129
  (0.9119,0.9873); test ensemble FAR 1/27 (0.0009,0.1897), recall 26/27
  (0.8103,0.9991); test single FAR 3/27 (0.0235,0.2916), recall 24/27
  (0.7084,0.9765). Small samples => wide intervals.
- CHECKPOINT: post-checkpoint reconciliation complete; proceeding to Phase 5/6.

### Phase 5/6 implementation (done)
- `configs/products.yaml`: default product expected_count=4, component_count=10,
  layout="5x2", uncertain_threshold=0.70, detector config, configurable
  classifier checkpoint list (swap in `runs/phase4/enh_final/model.pt` to compare).
- `src/pipeline.py inspect_packet_v2`: detector -> assign_grid -> classifier ->
  per-component GOOD/DEFECT/UNCERTAIN; FAIL on DEFECT, REVIEW on count/layout
  mismatch or UNCERTAIN; structured result + render_v2. Smoke-tested on a real
  val image (layout 5x2, 10 boxes, verdict FAIL as expected for that packet).
- `scripts/04_predict.py --pipeline v2 --product ...`, app_local sidebar toggle,
  server `STRAND_PIPELINE=v2` env var + `{"cmd":"pipeline","value":"v2"}` socket
  command; all default to v1/legacy. README has architecture, commands, product
  config and "what is and isn't generalised".
- py_compile OK; 14/14 unit tests pass.
- CHECKPOINT: Phase 5/6 complete. STOP for user confirmation; test is CLOSED.

## Final checkpoint (2026-12-09, test closed throughout)

### 1. Commit
Branch `two-stage-v2`, commit `e9b6608` "Two-stage v2 pipeline: detector, layout,
corrected v2 classifier, configs, tests and progress notes" (38 files). Committed:
code, tests, configs/, docs/PROGRESS.md, README, three small label CSVs.
Excluded by .gitignore: data_build/yolo*, crops_v2, processed_v2, label_audit,
runs logs, *.pt / *.onnx except the already-tracked `runs/phase4/enh_final/*`.
Git status clean after commit.

### 2. Deployment consistency
Decision from OOF CV + val ONLY (no test): deploy the **5-fold ensemble**, not the
single all-CV checkpoint. Evidence: OOF scores every crop with the fold model that
never trained on it (FAR 5/129, recall 124/129 at thr 0.70), while the single
last-epoch checkpoint was trained on all CV folds — including every val fold — so
no unbiased val evidence exists for it; end-to-end 106/106 with the ensemble leaked
fold 0 (4 of 5 models trained on it), honest fold-0-only was 105/106.
- Exported the ensemble: `runs/phase4/det_final/ensemble/fold{0..4}_{fp32,int8}.onnx`
  (`scripts/26_export_ensemble_onnx.py`), config paths configurable in
  `configs/products.yaml`; `src/pipeline.py` supports both .pt and .onnx.
- OOF fp32 vs INT8 (`runs/phase4/det_final/onnx_compare.json`, held-out model per
  crop): argmax agreement 0.9946, FAR 5/129 for BOTH, recall 124/129 for BOTH,
  FRR 9/424 for BOTH; max prob diff 0.0784. INT8 does NOT change FAR.
- CORRECTED performance statement: INT8 is NOT unconditionally faster. Properly
  benchmarked with warm sessions, 16 intra_op threads and 10-crop batches
  (`classifier_benchmark.json` + isolated re-runs): torch single 89 ms / ens5
  455 ms; ONNX fp32 single 43 ms / ens5 3473 ms; ONNX INT8 single 17 ms / ens5
  2763 ms. The earlier mixed-process measurement (INT8 3238 ms vs .pt 2675 ms)
  was distorted by thread contention. **Fastest with identical OOF FAR/recall is
  the torch 5-fold ensemble (455 ms), now the configured v2 default.**
- OPTIMISED full v2 latency (`latency_optimized.json`, real val, warm ONNX
  detector, photo downscaled once to max side 1280, crop-only `enhance_rgb`,
  tensors reused across ensemble): single median/p95 **692.9/782.8 ms**,
  ensemble **1063.1/1134.1 ms** (was 2174/2736 and 3238/4382 ms). Stage medians:
  read/resize 57.9, detector 51.6, assign_grid 1.1, crop 0.6, preprocess 487.5,
  classify single 76.6 / ensemble 361.1 ms. Preprocess (per-crop contrast
  stretch) is now the bottleneck. **Still does NOT fit the live server's
  per-frame budget** (v1 model stage ~16 ms); v2 is offline/snapshot only.

### 3. Packet-level OOF analysis — REVISED (`review_rate_reestimate.json`)
All 67 packets by ground truth: 13 good, 54 defective (dataset is heavily
defect-enriched). OOF covers 56 CV packets only (test closed): 12 good, 44 defective.
- Defective packets that would PASS: 0/44, 95% CI (0.0000, 0.0804).
- (a) Classifier good CV packets with UNCERTAIN: 2/12, CI (0.0209, 0.4841);
  with DEFECT prediction: 1/12, CI (0.0021, 0.3848); combined REVIEW-or-FAIL:
  3/12 = 0.25, CI (0.0549, 0.5719).
- (b) Detector count/layout mismatch on ALL 11 real val packets: 1/11 = 0.0909,
  CI (0.0023, 0.4128). Already-seen frozen-test aggregate mismatch 2/11 = 0.1818
  is descriptive only (test closed, no new evaluation).
- (c) First-order combined good-packet REVIEW-or-FAIL estimate:
  1-(1-0.25)(1-0.0909) = 0.3182; each part has its own interval above. The
  0.5833 figure from the previous checkpoint was based on only 2 val good
  packets and has been REMOVED.
- Production defect prevalence will be far below this dataset's 54/67, so almost
  all packets are good and the overall review rate approaches the good-packet
  rate above; with 12 good CV and 11 val packets it remains very uncertain.

### 4. Wrong crop in fold-0 end-to-end val
`PKT_20261027_105932_F2C7 R3C1`: true count 2, predicted 3, confidence 0.4745.
Below the 0.70 threshold => UNCERTAIN, so a defect was NOT passed as GOOD; the
packet would go to REVIEW, not PASS.

### 5. Known limitations and what is unverified
- Validated only on real 5x2 packets; other real layouts/counts unverified.
- Defect classes are sparse: count 1 = 8 crops, count 2 = 30, count 3 = 45 after
  corrections; per-class recall is noisy.
- FAR confidence intervals are wide (test ensemble 1/27, 95% CI 0.0009-0.1897);
  small test set cannot distinguish models.
- Live PWA and src/live.py untested on a real phone or real video.
- The 0.70 UNCERTAIN threshold was selected on the SAME OOF data used for its
  evaluation, so the reported FAR / review numbers are optimistic.
- INT8 matched fp32 FAR/recall/FRR on OOF (argmax agreement 0.9946, max prob diff
  0.0784) but was slower than torch for the ensemble; torch is now the default.
- Good-packet REVIEW-or-FAIL estimate 0.3182 (classifier 3/12 CV, detector 1/11
  val) is highly uncertain; a low-prevalence production line may send many good
  packets to REVIEW.
- Optimised v2 latency is 0.69 s (single) / 1.06 s (ensemble) per packet on this
  CPU; still not suitable for live streaming.

- CHECKPOINT: final checkpoint reached; STOP for user confirmation.

## Orientation / EXIF fix (branch fix/orientation, val + OOF only, test closed)

- DIAGNOSIS: `images/PKT_20261027_105800_2CCD.jpg` is 4032×3024 with EXIF
  orientation tag **6**. Raw pixels show the belts vertical; `ImageOps.exif_transpose`
  produces 3024×4032 with belts horizontal, matching training. **EXIF was the
  cause** — the v2 entry points were loading raw pixels. Test packet 2CCD was used
  ONLY to confirm the fix visually (`runs/predictions/..._result_v2.png`: 5x2,
  10 aligned boxes); no metrics from it were used for tuning or reporting.
- ONE shared loader `src/image_io.py load_image(path|bytes|PIL)` applies
  `ImageOps.exif_transpose` once and returns RGB; it is idempotent. Wired into
  `app_local.py`, `scripts/04_predict.py`, `src/pipeline.py`, `src/infer.py` and
  `server/app.py` decode() (so cv2 never sees the original EXIF tag).
  `tests/test_exif.py` covers orientations 1/3/6/8 + idempotence; 20/20 tests pass.
- Manual rotation: app_local sidebar buttons (90 left/right, 180, reset) are
  remembered per file and applied before detection, cropping, display and
  rendering; `04_predict.py --rotate {0,90,180,270}`. Manual rotation disables
  auto_orient. Sidebar note now shows v1 limitation text only for v1; v2 shows a
  detector/layout/rotation note.
- `src/pipeline.py auto_orient` (default true, config `auto_orient` and
  `orientation_ambiguous_margin=0.02`): scores 0/90/180/270 by summed detector
  confidence (0.5), count closeness (0.3), layout agreement (0.2), tie-break 0°.
  Reports `rotation_deg` and all scores; adds REVIEW reason "orientation ambiguous"
  when top two are within the margin.
- Crop canonicalisation: tall crops rotate 90 CCW (`canonicalise_crop`, unit test).
- Real VAL crop-rotation study (`crop_rotation_eval.json`, fold-0 model, 109 crops):
  upright raw 0.9908; rot180 raw **0.5963** — the classifier IS strongly 180-flip
  sensitive. Flip-averaging restores rot180 to 0.9633 but lowers upright to 0.9633.
  Canonicalisation fixes rot270 -> 0.9908 but hurts rot90 -> 0.5963 (fixed 90 CCW
  is the wrong direction for one sign). PROPOSAL (needs user approval, no retrain
  done): add random 0/90/180/270 flips to classifier training augmentation.
  Optional config `flip_average` (default false) applies TTA over 180° flips.
- Real rotated-photo check (`rotated_photos_val.json`): 5 real VAL photos rotated
  90/180/270 with PIL. In all 20 cases the chosen rotation was the correct inverse,
  detected count 10, layout 5x2, and verdict matched the upright version. 16/20
  carried "orientation ambiguous" because the top-two score gap was 0.0012-0.0031.
  The earlier v1 `rotate_90` stress result (recall 0.946) was AUGMENTED TEST data
  generated with training code and was OPTIMISTIC; this editor-style val check is
  the honest evidence.
- Known limits unchanged: real new layouts unverified; live PWA/phone/video untested.

## New-layout check (4 real photos, qualitative)

Branch `check/new-layouts` @ `2089c03`. Four real photos in
`images/new_random_oreintations/` (staggered layout, pale background, orange
belts; no EXIF tag) were run through A v2 auto-orient, B v2 rotation 0, C v1.
They were NOT added to data_build, labelled, committed, or used for any tuning;
test set and splits untouched. `configs/products.yaml` unchanged — `expected_layout`
was overridden to None in memory only. Full report: `docs/NEW_LAYOUT_CHECK.md`;
annotated images/contact sheet: `runs/layout_eval/new_orientations/`.
Facts: 10 detections in all 12 runs; auto-orient chose 270° on all four photos
and flagged all as "orientation ambiguous"; run A boxes are visibly misaligned
with the belts, run B boxes broadly follow them; v1's fixed grid ignores the
staggered layout; 6 UNCERTAIN components in run A (classifier confidence
0.431–0.647); no DEFECT statuses and no detector confidence below 0.6.
Timing: v2 auto 1.58–1.93 s, v2 rot0 1.36–1.43 s, v1 0.35–0.36 s per photo.
Four photos prove very little; no accuracy percentages reported; no settings
changed as a result. This is separate from the earlier optimistic augmented
rotate_90 stress test.
### Orientation diagnosis + ship decision (user-directed, no weight/margin tuning)
- Confusion matrix (true inverse rotation rows 0/90/180/270, chosen columns),
  44 val cases: 0→[20,0,24,0]; 90→[0,24,0,20]; 180→[16,0,28,0]; 270→[0,24,0,20].
- **Stage 1 (axis {0,180} vs {90,270}) accuracy 100% (176/176).**
  Stage 2 (0 vs 180) 52.27% (92/176). Margins: correct median 0.0084, wrong
  median 0.0008. The earlier 52% was caused by a clear bug: stage 2 used
  `_classify_variants`, which adds an internal 180° variant, so a photo and its
  180° rotation scored identically. Fixed to score the as-is crop; one val
  re-run in progress (no weight/margin search).
- Ship decision: `auto_orient: false` in configs/products.yaml (experimental).
  EXIF handles normal phone photos; manual `--rotate` / app buttons remain.
  Added non-rotating checks: `sideways_check` → REVIEW "photo appears sideways:
  use rotate" (uses 100%-accurate axis signal); `upside_down_check` → REVIEW
  "photo may be upside-down" (crop 180-flip top-1 margin, threshold calibrated
  once on val, reported). Auto-orient code path kept, documented as experimental.
- Safety evidence (`runs/val_eval/rotation_safety.json`, 11 val photos x 4 editor
  rotations, auto off, strict, ensemble): 44 runs, 36 defective rotations, 8 good.
  **Defective packets PASS: 0/36, 95% CI (0.0000, 0.0974).** Good packets PASS
  0/8, REVIEW 7/8. Sideways photos were caught by the sideways/geometry checks;
  180° photos were caught by the upside-down check. No defective packet passed
  in any rotated val photo -> v2 may become the app/script default.

## Finalisation (branch finalise/v2, test closed)

### Parts A/B progress
- A1 diagnosis (`runs/layout_eval/diagnose_orientation/diagnosis.json`): all five
  new-layout photos have NO EXIF tag. Detector input 640x640 letterboxed. Raw
  boxes correctly enclose belts in the DETECTOR frame; drawn on the displayed
  frame they are tall/misaligned. Causes: wrong rotation choice (count/layout
  scores saturated at 1.0 for every rotation; confidence differences tiny) and a
  box-mapping bug (processing-frame boxes drawn on displayed image). Not EXIF,
  not double-EXIF, not resize scaling.
- A2: single `src/box_mapping.map_boxes_to_display` covering 0/90/180/270 and
  resize; synthetic IoU=1.0 verified for all rotations. `tests/test_box_mapping.py`
  added (synthetic + 2 val photos x 4 EXIF tags x 4 manual rotations x auto on/off).
  Synthetic mapping tests PASS. The real-val matrix exposed detector variance
  under manual rotation (one val photo gives 11 boxes instead of 10 at 90/180 with
  auto off, for every EXIF tag) — this is NOT a mapping failure. Test now checks
  mapping self-consistency (raw detector frame -> displayed frame IoU >= 0.999)
  and reports detector count variance separately.
- A3: auto-orientation redesigned: stage 1 axis from box aspect prior
  (median 2.738 from 665 train boxes) + wide fraction + summed confidence; stage 2
  picks 0-vs-180/90-vs-270 by classifier top-1; expected count/layout only optional
  extra evidence. Margin and ambiguous flag returned. Val calibration running
  (`scripts/38_orientation_val_eval.py`, 11 photos x 4 rotations x 4 EXIF tags).
- A4: per-component orientation scores crop, 180 flip and both 90 directions;
  best top-1 kept, low-confidence disagreement -> UNCERTAIN. Eval script prepared.
- A5: geometry gate REVIEW for >30% boxes outside image, implausible median
  aspect, or IoU>0.5 duplicates.
- B1: ensemble disagreement (<4/5 agree -> UNCERTAIN) integrated; val proxy eval
  script prepared with explicit caveat.
- B2: `configs/products.yaml` now has `default` (strict) and `flexible` products;
  `--mode` in 04_predict.py and sidebar selector in app_local.py; flexible can
  never PASS without >=min_components and carries warning "count not verified".
- D2/D3: packaging scripts and README/RUNNING_V2 rewrite done; requirements-lock
  generated; zip not committed.

- End-to-end on real val (`runs/phase4/end_to_end_val.json`): 10/11 packets with
  exact component count; 1 count mismatch (110846_420C, known detector miss);
  106/106 matched crops classified correctly. Required a fix to src/layout.py:
  staggered columns were merged by global row clustering; rows are now clustered
  per column and aligned. 14/14 tests pass incl. new staggered-column regression.

### Phase 4 plan (after user decisions on the label audit)
(a) Report the OLD final model (`runs/phase4/enh_final`) metrics twice: with the
    original labels and with the proposed corrected labels, using crops rebuilt
    from the corrected bboxes (never the stale `data_build/crops` PNGs).
(b) Keep class 0 OUT of classifier training until genuine count-0 examples
    exist; treat missing components via the component-count check in
    `src/pipeline.py`, not as a classifier error. Decision needed: 5-class head
    (1-5) vs keeping a 6-class head with an untrained class 0. Class-0 recall
    will be reported as unreliable/undefined either way.
(c) Report frozen-test metrics with and without the corrected test crop
    (111055_88F7 R1C1) AND with and without PKT_20261027_110245_4F29, as
    separate aggregate lines (no per-packet test failures printed).
- Rebuild `data_build/crops/` and `data_build/processed/{enh,cs3}` from the
  corrected bboxes only AFTER the user confirms which corrections to apply.
  `data_build/splits.json` and `data_build/dataset.csv` stay untouched.

## Next steps (final list)
1. Capture a proper session with `packet_capture_v2`: new layouts, MANY good
   packets, and defect-rich arrangements for counts 1–3. Needed before any
   accuracy claim outside 5x2.
2. Real-phone / real-video test of the live PWA and `src/live.py` (never done).
3. Flip-augmentation retraining experiment (fold 0 first) to fix 0-vs-180
   sensitivity (0.991 → 0.596 on val) — only after user approval.
4. If auto-orientation is ever re-enabled, re-calibrate stage 2 on new val data
   after fixing the variant bug; current measured accuracy must be reported
   alongside the code.

## Key constraints / reminders
- Keep `src/localize.py`, `03_train.py`, `04_predict.py`, `app_local.py`, `server/`,
  `runs/phase4/enh_final` and `app.py` untouched. Grid localiser stays as fallback.
- No test leakage; packet-level splits only; fixed seeds; log config+metrics to runs/.
- CPU only: estimate before long runs, background + logs, checkpoint often.
- Final report separates: (a) real frozen-test, (b) augmented/synthetic stress only,
  (c) untested (real new layouts, real phone/video).
