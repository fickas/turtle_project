# Terrapin Detection Pipeline — Results on Verified Ground Truth and the Operating-Threshold Decision

**Prepared by:** [NAME], Hop Skip Technologies
**Date:** [DATE]
**Status:** Results are from the 2026-08-27/28 confirmation evaluation on the
fully verified ground truth, using the archived model configuration
(bundles probe-v2-cleanGT / inception-v2-cleanGT). All numbers are
cross-validated — every score comes from a model that never trained on that
image — and reproducible from the archived run configurations.

*Note on comparability: these figures are slightly lower than interim numbers
circulated earlier in August. The earlier evaluation contained a subtle
optimism (model selection was influenced by the evaluation images); the
current protocol removes it. The numbers below are the citable ones.*

---

## Summary

Following the August 12 review, we re-verified every turtle annotation in the
survey imagery, added a second detection model, and combined the two models
into an ensemble. The headline result: at the recommended operating point the
system shows **0.94 precision** — roughly 15 of every 16 boxes it draws
contain a turtle — while flagging **45 of 46** turtle-free images with zero
boxes. This directly addresses the false-positive ("empty-frame multiplier")
concern raised at the review.

The system's misses are not random: they concentrate almost entirely in
turtles that the human reviewer independently flagged as marginal (barely
visible, submerged, or clustered) during blind verification. [FILL: unflagged
concession rate from the FN-analysis cell, e.g. "On clearly visible turtles
the system finds ~9 in 10."]

Detection has two stages, and each loses some turtles. Stage 1 (candidate
generation) boxes about **90%** of verified turtles; stage 2 (scoring) then
finds 55–81% of the boxed ones depending on the threshold. End-to-end, the
recommended setting counts roughly **2 of every 3 verified turtles at 0.94
precision**. Section 5 presents this week's measurements showing a concrete,
tested path to raising that in the next processing cycle.

One decision is needed from the team: **the operating threshold** (Section 3).
It will then be frozen so that counts are comparable across flights and years.

---

## 1. Ground truth: what the system is measured against

Every number in this report is relative to a re-verified reference set:

- **92** survey images (**46** with turtles, **46** without), from the
  June 2026 Broad Marsh East flights (P038 survey; P042 targeted)
- **[N-POINTS]** individually verified turtle locations
- Each turtle tagged during **blind review** (no model output visible) with
  visibility flags: *subtle* (hard to spot), *submerged*, *clustered*
- **[PCT-FLAGGED]%** of all verified turtles carry at least one difficulty
  flag — most terrapins visible from ~14 m altitude are marginal detections
  even for a careful human. This shapes everything below.

Two findings from the verification process itself are worth the team's
attention:

1. **Label errors, not model weakness, drove much of the earlier poor
   performance.** After correcting duplicated and disputed annotations, the
   original CLIP-based scorer performed far better than previously reported.
2. **The model found turtles the human review missed.** Auditing the
   system's highest-confidence "false positives" revealed **[N-FOUND ≈ 5–7]**
   genuine turtles absent from the ground truth, including one on an image
   previously classified as empty and a 19th turtle on the largest
   aggregation frame. These were confirmed at full resolution and added
   (recorded as model-assisted annotations, kept distinguishable from blind
   annotations). This is the human-and-model cross-checking loop working as
   intended.

> **[IMAGE: FP-audit example — a model-found turtle, before/after
> annotation]** `[DROPBOX-LINK-1]`

---

## 2. Turtles the system can never box (candidate-generation misses)

The pipeline works in two stages: stage 1 proposes candidate boxes
(segmentation), stage 2 scores each box (the models). A turtle that never
receives a box in stage 1 **cannot be recovered by any threshold setting** —
so these misses must be reported separately from the threshold discussion.

- Box coverage: approximately **90%** of verified turtles receive at least
  one candidate box ([N-COVERED]/[N-POINTS])
- The **17** never-boxed turtles concentrate heavily in the aggregation
  (cluster) frames — the piles of basking turtles where animals sit
  shell-to-shell — plus a few submerged or camouflaged singletons
- Technical cause: at survey altitude a terrapin spans only ~20–35 pixels,
  and the segmenter samples the image on a grid; small, low-contrast objects
  can fall between grid points, and touching animals can merge into a single
  oversized region

> **[IMAGE: contact sheet of never-boxed turtles — white circle marks the
> verified location]** `[DROPBOX-LINK-2]`
>
> Most of these are difficult to see even with the location circled — they
> are physical limits of the imagery, not tuning failures.

This ceiling is not fixed. Section 5 reports this week's direct measurements
of what denser search recovers and what it costs.

---

## 3. The threshold decision (team input needed)

Stage 2 assigns each candidate box a score from the two-model ensemble.
The **threshold** — the score above which a box is shown to a reviewer — is
a policy choice that trades how many turtles are found against how much junk
a reviewer must dismiss. It belongs to the team, not to the software.

How to read the table: each row is one possible threshold setting.
*Precision* = fraction of shown boxes that are real turtles. *Recall (boxed)*
= fraction of boxed turtles found. *Recall (all)* = fraction of ALL verified
turtles found — i.e. recall (boxed) × the ~0.90 coverage from Section 2;
this is the honest end-to-end number. *Clean empties* = turtle-free images
with zero boxes shown.

| Setting | Precision | Recall (boxed) | Recall (all) | Clean empties |
|---|---|---|---|---|
| A (recall-leaning) | 0.85 | 0.81 | ~0.73 | 41/46 |
| **B (recommended)** | **0.94** | **0.73** | **~0.66** | **45/46** |
| C (precision-leaning) | 0.99 | 0.66 | ~0.59 | 46/46 |
| D (near-zero junk) | 1.00 | 0.55 | ~0.50 | 46/46 |

For a fuller picture, the sweep is continuous: e.g. between A and B sits
0.87 precision at 0.77 boxed recall (43/46 clean). The team can pick any
point; A–D are anchors. [OPTIONAL: add boxes-per-image medians from the
operating-table cell if the team wants the workload view.]

Context for the choice:

- **What the misses look like.** At setting B, the turtles NOT found are
  overwhelmingly the flagged-marginal ones: [PCT-SUBTLE-MISSED]% of subtle
  and [PCT-SUBM-MISSED]% of submerged turtles are conceded, versus only
  [PCT-UNFLAG-MISSED]% of clearly visible ones. In plain terms: **the system
  reliably counts the turtles a person can see, and mostly concedes the ones
  a person struggles with.**

> **[IMAGE: contact sheet of turtles conceded at setting B, with difficulty
> flags]** `[DROPBOX-LINK-3]`

- **What the false positives look like.** At setting B, the boxes shown
  that are NOT turtles are [N-FP] in total across the whole 92-image set —
  typical examples: a fish near the surface, floating debris, white shell
  on rock.

> **[IMAGE: the false positives at setting B]** `[DROPBOX-LINK-4]`

- **How to think about the reviewer's cost.** Precision is the cost per box
  reviewed; recall is the cost per turtle counted. Because the workflow
  includes human confirmation of flagged frames regardless, a lower
  threshold is cheaper than it looks — the reviewer dismisses a junk box in
  a second, while a turtle conceded by a high threshold is only recovered if
  the reviewer happens to scan unboxed marsh.

**Recommendation:** setting **B** (0.94 precision, ~2/3 of all verified
turtles, 45/46 clean empties). Once chosen, the threshold is frozen and
recorded with the model configuration; future flights are scored at the same
setting so counts are comparable year over year. Changing it later is
possible but restarts the comparability clock.

**Interpretation note for counts:** at any of these settings the system
undercounts by design (it concedes marginal turtles to keep false positives
near zero). The count is therefore an **index of clearly visible terrapins**
under the flight's conditions (season, tide, time of day) — the appropriate
quantity for trend monitoring, provided conditions and threshold are held
consistent. A stable protocol matters more than a complete count.

---

## 4. Production run and validation (after the threshold is chosen)

1. **Score the unreviewed image batch** (~455 images) with the frozen
   configuration — the system's first production run. Output: candidate
   detections for human confirmation, ordered most-likely-first, plus a
   per-image review queue in the labeling app.
2. **Human review of every production frame** in the app. Each shown box is
   confirmed (turtle) or dismissed (not a turtle), and any turtle with no
   box is added by hand. This yields the production deliverable — a
   confirmed count — and simultaneously measures the system's **real-world
   precision and recall**, to be compared against the table above. Agreement
   between production and evaluation numbers is the strongest evidence the
   evaluation was honest.
3. **Confirmations and corrections feed back into training** — confirmed
   boxes as positives, dismissed boxes as vetted negatives, hand-added
   turtles as the highest-value new training examples (they are exactly
   what the system currently misses).

---

## 5. Next cycle: the measured path to higher recall

This week we tested, on the nine hardest images (the ones holding most
never-boxed turtles, 77 verified turtles total), whether denser candidate
search recovers the stage-1 misses. Results, all measured rather than
projected:

- **Denser search works.** The best affordable configuration boxes
  **69 of 77** turtles on these images, against **60 of 77** for the current
  production configuration. Most of the newly boxed turtles are cluster
  members — the aggregation undercounts shrink most.
- **Half the recovered turtles are found immediately.** Scoring the newly
  boxed turtles through the current (unretrained) models, 7 of 14 already
  clear the recommended threshold, and several more sit just under it. The
  models have never seen these turtle types as training examples; retraining
  after adoption converts more of them.
- **The junk cost is negligible:** of ~4,400 additional non-turtle
  candidates produced by denser search on these images, only 9 crossed the
  threshold (0.2%).
- **The floor is small and measured.** Direct probing shows all but **2 of
  77** turtles on these images are reachable by some segmentation setting —
  the two exceptions are submerged animals with no visible boundary at this
  resolution.
- **The cost is compute, not accuracy:** the denser setting takes ~5 minutes
  per image versus ~1–1.5 today. Feasible for the annual survey volume
  (one to two overnight runs), and a planned two-stage design — a fast
  screening model that directs the expensive search only at suspicious image
  regions — removes most of this cost while reaching turtles no uniform
  search can.

**Recommended sequence:** adopt the denser configuration for the next
processing cycle — regenerate candidates, retrain both models on the
expanded turtle set, re-derive the threshold table, and only then begin
large-scale labeling (the change renumbers candidate boxes, so it must
precede labeling). Expected effect: coverage rises from ~90% toward ~96%,
and end-to-end recall at B-level precision moves from ~2/3 toward ~3/4 or
better, with the exact figure re-measured rather than promised.

---

*Appendix (available on request): full threshold sweep tables for each model
and the ensemble; per-turtle miss lists with difficulty flags and scores;
dense-search factorial results; run-configuration archives (model versions,
training-data checksums, thresholds) for every result above.*
