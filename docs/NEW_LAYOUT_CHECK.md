# New-layout check: 4 real photos (qualitative, no tuning)

Branch `check/new-layouts`, base `fix/orientation` @ `2089c03`. Configs, models,
thresholds and splits were NOT changed. `configs/products.yaml` was NOT edited:
`expected_layout` was overridden to `None` **in memory** by the evaluation script
(`scripts/35_eval_new_layouts.py`) via `dict(load_product("default"), expected_layout=None)`.
Run B additionally set `auto_orient=False` in memory. The 4 photos were not added
to `data_build/`, not labelled, and are left untracked. No test packet was used.

Photos: `images/new_random_oreintations/1_new_or.jpeg` … `4_new_or.jpeg`
(sizes 1600×1235 / 1356 / 1421 / 1464; **no EXIF orientation tag**).

Annotated outputs: `runs/layout_eval/new_orientations/{v2_auto,v2_rot0,v1}/`.
Contact sheet: `runs/layout_eval/new_orientations/contact_sheet.jpg`.
Machine-readable results: `runs/layout_eval/new_orientations/results.json`.

## 1. Per photo and run

| Photo | Run | Detected | Inferred layout | Chosen rot | Verdict | Reasons | ms |
|---|---|---:|---|---:|---|---|---:|
| 1 | A v2 auto | 10 | 3x1 | 270 | REVIEW | orientation ambiguous | 1934 |
| 1 | B v2 rot0 | 10 | 5x3 | 0 | PASS | none | 1370 |
| 1 | C v1 | 10 | 5x2 fixed grid | 0 | FAIL | none (v1 reports no reasons) | 364 |
| 2 | A v2 auto | 10 | 3x3 | 270 | REVIEW | orientation ambiguous, uncertain_component | 1704 |
| 2 | B v2 rot0 | 10 | 5x3 | 0 | REVIEW | uncertain_component | 1379 |
| 2 | C v1 | 10 | 5x2 fixed grid | 0 | PASS | none | 354 |
| 3 | A v2 auto | 10 | 3x3 | 270 | REVIEW | orientation ambiguous, uncertain_component | 1607 |
| 3 | B v2 rot0 | 10 | 5x3 | 0 | REVIEW | uncertain_component | 1361 |
| 3 | C v1 | 10 | 5x2 fixed grid | 0 | PASS | none | 353 |
| 4 | A v2 auto | 10 | 3x2 | 270 | REVIEW | orientation ambiguous, uncertain_component | 1576 |
| 4 | B v2 rot0 | 10 | 3x2 | 0 | REVIEW | uncertain_component | 1427 |
| 4 | C v1 | 10 | 5x2 fixed grid | 0 | FAIL | none | 364 |

Orientation scores (A): every candidate received count=1.0 and layout=1.0; only
`conf` differed, and 270° was marginally highest in all four photos:
photo 1 totals 0/90/180/270 = 0.8892/0.9097/0.8918/**0.9172**;
photo 2 = 0.8915/0.9020/0.8866/**0.9022**;
photo 3 = 0.8853/0.9067/0.8839/**0.9078**;
photo 4 = 0.8769/0.8986/0.8863/**0.9012**.
All four were flagged "orientation ambiguous" (top-two gaps 0.0002–0.0205).

## 2. Per-component table for run A (v2 auto)

Counts below are model outputs, **not** ground truth. `box` = detector confidence,
`clf` = classifier confidence.

Photo 1 (layout 3x1, all boxes 0.79–0.86, all predicted 4, all GOOD):
#2 R1C1 box .833 clf .965; #3 R1C1 .832/.947; #6 R1C1 .822/.897;
#8 R1C1 .811/.886; #9 R1C1 .791/.950; #0 R2C1 .858/.860; #4 R2C1 .826/.866;
#5 R2C1 .823/.935; #7 R2C1 .822/.841; #1 R3C1 .843/.767.

Photo 2 (layout 3x3): #2 R1C1 .799/4/.947 GOOD; #7 R1C2 .770/4/.930 GOOD;
#4 R1C3 .792/4/.955 GOOD; #6 R1C3 .772/4/.863 GOOD; #8 R1C3 .763/4/.935 GOOD;
#3 R2C1 .797/4/.830 GOOD; #9 R2C2 .754/4/.872 GOOD; #1 R2C3 .816/4/.874 GOOD;
#5 R2C3 .777/4/.961 GOOD; #0 R3C3 .827/**3**/.647 **UNCERTAIN**.

Photo 3 (layout 3x3): #6 R1C1 .794/4/.955 GOOD; #4 R1C2 .805/4/.853 GOOD;
#2 R1C3 .822/4/.950 GOOD; #3 R1C3 .809/4/.892 GOOD; #7 R1C3 .784/4/.938 GOOD;
#0 R2C1 .837/4/.777 GOOD; #9 R2C2 .778/4/**.622 UNCERTAIN**; #5 R2C3 .797/4/.741 GOOD;
#8 R2C3 .778/4/.904 GOOD; #1 R3C3 .824/**3**/.532 **UNCERTAIN**.

Photo 4 (layout 3x2): #7 R1C1 .783/**3**/.431 **UNCERTAIN**; #2 R1C2 .808/4/.925 GOOD;
#4 R1C2 .796/4/.917 GOOD; #5 R1C2 .793/4/.930 GOOD; #9 R1C2 .755/4/.939 GOOD;
#3 R2C2 .808/4/.818 GOOD; #6 R2C2 .784/4/.957 GOOD; #8 R2C2 .766/4/.890 GOOD;
#0 R3C1 .831/4/**.604 UNCERTAIN**; #1 R3C2 .825/**3**/.531 **UNCERTAIN**.

No DEFECT statuses appeared in run A. No detector confidence below 0.6 in any
run A/B; the UNCERTAIN flags came from classifier confidence below 0.70.

## 3. Images

- Run A per photo: `runs/layout_eval/new_orientations/v2_auto/1_new_or_v2_auto_2.png`
  (and `2_new_or_v2_auto.png`, `3_new_or_v2_auto.png`, `4_new_or_v2_auto.png`).
- Run C per photo: `runs/layout_eval/new_orientations/v1/1_new_or_v1_2.png`
  (and `2_new_or_v1.png`, `3_new_or_v1.png`, `4_new_or_v1.png`).
- All 4 photos × 3 runs contact sheet:
  `runs/layout_eval/new_orientations/contact_sheet.jpg`.

Zoomed crops of the UNCERTAIN components are in
`runs/layout_eval/new_orientations/zooms/` (one PNG per flagged component).

## 4. Failure inspection (visual description only)

Run A (auto): in all four annotated images the green boxes are narrow, roughly
vertical strips over the photo, while the belts lie horizontally. Most belts do
not have a box that encloses them; several strips cross two belts or cut a belt in
half. The boxes therefore look inconsistent with the visible components. No
duplicate boxes are obvious, and all strip confidences printed on the image are
above 0.6. UNCERTAIN crops (zooms) show: photo 2 R3C3, photo 3 R2C2 and R3C3,
photo 4 R1C1, R3C1 and R3C2 — each zoom shows orange belt material on a pale
background, with the marked rectangle cutting across belt boundaries in run A.

Run B (rotation 0): boxes are the usual wide rectangles and sit on the visible
belts much more plausibly; in photos 1–3 a few boxes straddle the boundary
between two stacked belts, and the top-right belt in photo 1 has a box that
extends onto empty plastic. No obvious duplicate boxes. One UNCERTAIN in photo 2
and two each in photos 3 and 4; their zooms are in the same folder.

Run C (v1): the fixed 5×2 grid clearly does not follow the staggered layout.
Photo 1: several boxes cover two belts or only part of a belt, the top-right
component is partly outside the grid, and R1C1 is UNCERTAIN (58%). Photo 2: the
grid reaches only part of the stack; boxes on the right cover the top-right belt
and empty plastic. Photo 3: similar partial/overlapping boxes, verdict PASS.
Photo 4: grid rows miss the lower components; R5C1 is UNCERTAIN (24%) and the
verdict is FAIL. No detector confidences exist for v1 (fixed grid).

## 5. Layout step check (box centres → row/col)

Centres are in pixels of the annotated image. Run A coordinates are in the frame
used internally for detection, so they do not match the displayed original —
this is visible in the images above.

Photo 1 (A): centres ~(473,354),(265,364),(683,354),(863,365),(1055,375),
(362,872),(572,859),(989,852),(771,858),(955,1300) → assignments R1C1 ×5,
R2C1 ×4, R3C1 ×1. Three y-bands were formed sensibly, but every box was put in
column 1, so the third column was not represented.
Photo 1 (B): 10 centres in three rough x-groups (left ~200, middle ~600, right
~1100) and five y-bands → layout 5x3, with some rows having boxes in only one
or two columns. Grouping looks broadly sensible for a staggered packet.

Photo 2 (A): centres in three y-bands (~310, ~790, ~1230) and several x-groups;
assignments put five boxes in R1 (C1,C2,C3,C3,C3), four in R2, one in R3 —
multiple boxes share R1C3 and R2C3, so columns were merged within a row.
Photo 2 (B): layout 5x3 — five y-bands, three x-groups.

Photo 3 (A): similar to photo 2, 3x3 with R1C3 ×3 and R2C3 ×2 (columns merged).
Photo 3 (B): 5x3.

Photo 4 (A and B): centres form three y-bands and two clear x-groups → 3x2;
the extra staggered column is not represented as a third column.

## 6. Summary — facts vs guesses

Facts: all 12 runs detected exactly 10 boxes. Auto-orientation selected 270° for
all four photos even though the stored images already look upright, and every
candidate scored layout=1.0 and count=1.0, so only small confidence differences
drove the choice; all four were flagged "orientation ambiguous". In run A the
annotated boxes are visibly misaligned with the belts; in run B they broadly
follow them. v1's fixed grid visibly ignores the staggered arrangement. Six
components across photos 2–4 were UNCERTAIN in run A; classifier confidences
ranged 0.431–0.647 for those. No DEFECT status and no detector confidence below
0.6 occurred. Timing: v2 auto 1.58–1.93 s, v2 rot0 1.36–1.43 s, v1 0.35–0.36 s.

Guesses (not established): the 270° choice may stem from the layout score being
saturated for every rotation on a non-5x2 packet; the low classifier confidences
may reflect the unfamiliar pale background/orange belt colour; the repeated
column assignments may reflect the staggered centres confusing column clustering.
The run A misalignment appears to be an orientation/rendering bookkeeping issue,
not a detector miss, because the same images under run B produce plausible boxes.
These are four photos; they prove very little. **No accuracy percentages are
reported, and nothing was tuned or changed as a result.**
