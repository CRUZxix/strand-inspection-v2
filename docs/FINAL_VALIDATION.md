# Final validation (val + OOF only; test closed)

| Metric | Value | Data | Caveat |
|---|---:|---|---|
| Detector val exact-count (conf .45/iou .5) | 0.9091 | real val | 10/11 packets |
| Detector val mAP50-95 | 0.5961 | real val |  |
| Classifier CV OOF FAR | 5/129 = 0.0388 95% CI [0.0127, 0.0881] | OOF CV | threshold 0.70 chosen on same OOF data -> optimistic |
| Classifier CV OOF defect recall | 124/129 = 0.9612 95% CI [0.9119, 0.9873] | OOF CV | optimistic |
| Classifier CV OOF FRR | 9/424 = 0.0212 | OOF CV | from threshold_analysis.json |
| Packet good REVIEW-or-FAIL estimate | 0.3182 | OOF CV + real val | 12 good CV, 8 good val runs |
| Rotation-choice accuracy (before stage-2 fix) | 0.5227 | 176 val cases | stage1 axis 100%; stage2 52% due to bug; fixed re-run pending |
| Upright val flagged ambiguous (before fix) | 0.9091 | real val | target near 0% |
| v2 latency median (single / ensemble ms) | 692.9 / 1063.1 | real val CPU | stage medians: read 58, detect 52, grid 1, crop 1, preprocess 488 ms |
| Disagreement rule FAR (proxy) | 0.0 | real val (proxy) | models 1-4 trained on val fold 0; adds 1 review crop |
| Rotated val defective packets PASS | 0/36 CI [0.0, 0.0974] | real val x 4 rotations | auto off, strict, final ensemble; 0 defective packets passed |
| Rotated val good packets REVIEW | 7/8 CI [0.4735, 0.9968] | real val x 4 rotations | 8 good runs |

All figures are from saved outputs; no new test evaluation was performed.
