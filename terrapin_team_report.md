# Terrapin Detection Pipeline — Results on Verified Ground Truth and the Operating-Threshold Decision

**Prepared by:** Stephen Fickas, Hop Skip Technologies
**Date:** August 24, 2026
**Status:** Results below are from the August 23rd evaluation on the
fully verified ground truth. All numbers are cross-validated (every score
comes from a model that never trained on that image) and reproducible from
archived run configurations.

---

## Summary

Following the August 12 review (zoom meeting), I re-verified every turtle annotation in the
survey imagery, added a second detection model, and combined the two models
into an ensemble. This report shows the results of the ensemble as a threshold table that trades Precision against Recall. It will be up to the team to decide the balance to go forward with, i.e., **the operating threshold** (Section 3).
It will then be frozen so that counts are comparable across flights and years.

The report also gives thumbnail images of various results along the way, including the turtles that were missed completely (never made it to the models for training), the turtles that were missed by the model (false negatives) at a specific threshold value, and the non-turtles that were classified as turtles (false positives) at that same threshold.

One item in the results to pay attenion to is the "clean" percentage, in essence, the number of frames that contained no turtles and the subset of these frames where false positives were found. This is an important metric, given that the number of non-turtle frames vastly outnumbers the frames with turtles, so it is a large multiplier of the false-positive set if precision is set too low.

The system's misses are not random: they concentrate almost entirely in
turtles that the human reviewer independently flagged as marginal (barely
visible, submerged, or camouflaged) during blind verification. On clearly
visible turtles, the system finds **[UNFLAGGED-RECALL]%**.

---

## 1. Ground truth: what the system is measured against

Every number in this report is relative to a re-verified reference set:

- **[N-FRAMES]** survey images ([N-TURTLE-FRAMES] with turtles,
  [N-EMPTY-FRAMES] without), all from the [DATE] Broad Marsh East flights
- **[N-POINTS]** individually verified turtle locations
- Each turtle tagged during **blind review** (no model output visible) with
  visibility flags: *subtle* (hard to spot), *submerged*, *clustered*
- **[PCT-FLAGGED]%** of all verified turtles carry at least one difficulty
  flag — most terrapins visible from ~14 m altitude are marginal detections
  even for a careful human. This shapes everything below.

One finding from the verification process itself are worth the team's
attention: **The model found turtles the human review missed.** Auditing the
   system's highest-confidence "false positives" revealed [N-FOUND] genuine
   turtles absent from the ground truth, including [N-455] on an image
   previously classified as empty. These were confirmed at full resolution
   and added (recorded as model-assisted annotations, kept distinguishable
   from blind annotations). This is the human-and-model
   cross-checking loop working as intended.

> **[IMAGE: FP-audit example — a model-found turtle, before/after
> annotation]** `[[DROPBOX-LINK-1](https://www.dropbox.com/scl/fi/38y3pdc74u3zmeo776lb6/Screenshot-2026-08-21-at-11.34.49-AM.png?rlkey=ryw2r5dozk67rdw92seal72x0&raw=1)]`

---

## 2. Turtles the system can never box (candidate-generation misses)

The pipeline works in two stages: stage 1 proposes candidate boxes
(segmentation), stage 2 scores each box (the models). A turtle that never
receives a box in stage 1 **cannot be recovered by any threshold setting** —
so these misses must be reported separately from the threshold discussion.

- Box coverage: **[N-COVERED]/[N-POINTS]** verified turtles
  (**[COVERAGE]%**) receive at least one candidate box
- The **[N-NEVER-BOXED]** never-boxed turtles break down as:
  [N-SUBTLE-NB] subtle, [N-SUBM-NB] submerged, [N-CLUST-NB] clustered,
  [N-UNFLAG-NB] unflagged
- Technical cause: at survey altitude a terrapin spans only ~20–35 pixels,
  and the segmenter's sampling grid can miss objects that small when they
  have weak contrast against mud or turbid water

> **[IMAGE: contact sheet of never-boxed turtles — white circle marks the
> verified location]** `[DROPBOX-LINK-2]`
>
> Most of these are difficult to see even with the location circled — they
> are physical limits of the imagery, not tuning failures.

**Can denser sampling recover them?** We tested doubling the segmenter's
sampling density on the affected images: it recovered
**[N-RECOVERED]/[N-NEVER-BOXED]** of the never-boxed turtles at a cost of
**[INFLATION]×** more candidates per image (≈2× compute).
[CHOOSE ONE:]
[IF RECOVERY STRONG:] We recommend adopting the denser setting for the next
processing cycle. This must happen **before** large-scale labeling begins in
the review app, because the change renumbers all candidate boxes.
[IF RECOVERY WEAK:] The remaining misses lack a segmentable boundary at any
sampling density; we recommend keeping the current setting and reporting
counts as counts of *boxable* turtles.

![Figure 1 — unboxed turtles](https://www.dropbox.com/scl/fi/smu9m7mtegk6dcsjbog43/Screenshot-2026-08-24-at-11.46.10-AM.png?rlkey=fxrzm31cg9b10krn4qy8z3x3c&raw=1)
---

## 3. The threshold decision (team input needed)

Stage 2 assigns each candidate box a score from the two-model ensemble.
The **threshold** — the score above which a box is shown to a reviewer — is
a policy choice that trades how many turtles are found against how much junk
a reviewer must dismiss. It belongs to the team, not to the software.

How to read the tables: each row is one possible threshold setting.
*Precision* = fraction of shown boxes that are real turtles. *Recall (boxed)*
= fraction of boxed turtles found; 
*Clean empties* = turtle-free images with zero false positives.

### Appendix A — Full threshold sweeps (post-verification ground truth, cross-validated scores; 30,993 candidates, all matched across models)

#### CLIP + logistic probe

| t | recall | precision | F1 | clean empties |
|---|---|---|---|---|
| 0.327 | 1.000 | 0.054 | 0.102 | 4/46 |
| 0.510 | 0.960 | 0.121 | 0.216 | 6/46 |
| 0.726 | 0.920 | 0.356 | 0.513 | 20/46 |
| 0.764 | 0.888 | 0.429 | 0.578 | 20/46 |
| 0.830 | 0.848 | 0.582 | 0.691 | 26/46 |
| 0.871 | 0.808 | 0.721 | 0.762 | 33/46 |
| 0.889 | 0.776 | 0.746 | 0.761 | 34/46 |
| 0.906 | 0.736 | 0.767 | 0.751 | 34/46 |
| 0.920 | 0.696 | 0.837 | 0.760 | 37/46 |
| 0.925 | 0.664 | 0.830 | 0.738 | 37/46 |
| 0.949 | 0.624 | 0.929 | 0.746 | 43/46 |
| 0.955 | 0.584 | 0.924 | 0.716 | 43/46 |
| 0.961 | 0.552 | 0.972 | 0.704 | 44/46 |
| 0.968 | 0.512 | 0.970 | 0.670 | 44/46 |
| 0.972 | 0.472 | 1.000 | 0.641 | 46/46 |

#### Fine-tuned Inception v3

| t | recall | precision | F1 | clean empties |
|---|---|---|---|---|
| 0.000 | 1.000 | 0.004 | 0.008 | 0/46 |
| 0.001 | 0.960 | 0.014 | 0.028 | 0/46 |
| 0.011 | 0.920 | 0.095 | 0.172 | 1/46 |
| 0.049 | 0.888 | 0.197 | 0.322 | 8/46 |
| 0.120 | 0.848 | 0.297 | 0.440 | 11/46 |
| 0.359 | 0.808 | 0.502 | 0.620 | 21/46 |
| 0.590 | 0.776 | 0.610 | 0.683 | 27/46 |
| 0.790 | 0.736 | 0.719 | 0.727 | 31/46 |
| 0.870 | 0.696 | 0.813 | 0.750 | 38/46 |
| 0.954 | 0.664 | 0.902 | 0.765 | 40/46 |
| 0.971 | 0.624 | 0.940 | 0.750 | 42/46 |
| 0.984 | 0.584 | 0.961 | 0.726 | 44/46 |
| 0.991 | 0.552 | 0.986 | 0.708 | 46/46 |

#### Two-model ensemble (recommended configuration)

| t | recall | precision | F1 | clean empties |
|---|---|---|---|---|
| 0.473 | 1.000 | 0.008 | 0.016 | 0/46 |
| 0.859 | 0.960 | 0.066 | 0.124 | 2/46 |
| 0.967 | 0.920 | 0.284 | 0.434 | 12/46 |
| 0.981 | 0.888 | 0.466 | 0.612 | 22/46 |
| 0.988 | 0.848 | 0.654 | 0.739 | 33/46 |
| 0.991 | 0.808 | 0.759 | 0.783 | 38/46 |
| 0.993 | 0.776 | 0.874 | 0.822 | 43/46 |
| 0.995 | 0.736 | 0.920 | 0.818 | 43/46 |
| **0.996** | **0.696** | **0.978** | **0.813** | **45/46** |
| 0.997 | 0.664 | 0.976 | 0.790 | 45/46 |
| 0.997 | 0.624 | 1.000 | 0.768 | 46/46 |
| 0.997 | 0.584 | 1.000 | 0.737 | 46/46 |
| 0.998 | 0.520 | 1.000 | 0.684 | 46/46 |

Context for the choice:

- **What the misses look like.** At setting B, the turtles NOT found are
  overwhelmingly the flagged-marginal ones: [PCT-SUBTLE-MISSED]% of subtle,
  [PCT-SUBM-MISSED]% of submerged, versus only [PCT-UNFLAG-MISSED]% of
  clearly visible turtles. In plain terms: **the system reliably counts the
  turtles a person can see, and mostly concedes the ones a person struggles
  with.**

> **[IMAGE: contact sheet of turtles conceded at setting B, with difficulty
> flags]** `[DROPBOX-LINK-3]`

- **What the false positives look like.** At setting B, the boxes shown that
  are NOT turtles are [N-FP] in total across the whole set — typical examples:
  [FP-EXAMPLES, e.g., a fish near the surface, floating debris, white shell
  on rock].

> **[IMAGE: the false positives at setting B]** `[DROPBOX-LINK-4]`

- **Comparison to the single-model baseline.** The ensemble reaches
  [P-B] precision at [RB-B] recall where the best single model managed
  [P-SINGLE] — the two models fail on different candidates, and combining
  them cancels much of the disagreement.

**Recommendation:** setting **B** ([PRECISION-B] precision, [RA-B] of all
verified turtles, [CE-B] clean empties). Once chosen, the threshold is
frozen and recorded with the model configuration; future flights are scored
at the same setting so counts are comparable year over year. Changing it
later is possible but restarts the comparability clock.

**Interpretation note for counts:** at any of these settings the system
undercounts by design (it concedes marginal turtles to keep false positives
near zero). The count is therefore an **index of clearly visible terrapins**
under the flight's conditions (season, tide, time of day) — the appropriate
quantity for trend monitoring, provided conditions and threshold are held
consistent.

### False negatives - actual turtles missed

Note the score of each turtle. By moving the threshold, more turtles would be picked up. The problem is that more non-turtles would be picked up as well. It is a balancing act.

![Figure 2 — false negatives - actual turtles missed](https://www.dropbox.com/scl/fi/eev45mk6xoyct2v5hxhcq/ensemble_fn_sheet_p93-1.png?rlkey=mdpq4vrn23kbquxqpuje651zn&raw=1)

### False positives non_turtles counted as turtles

Note that it is unclear in several cases whether they actually are turtles or not.

![Figure 3 — false positives - non-turtles found](https://www.dropbox.com/scl/fi/rwrlkghb3oapmeso77lw9/ensemble_fp_sheet_p93.png?rlkey=upzvcxlma327qrdmaqpzo49h0&raw=1)
---

## 4. What happens next

1. **Score the unreviewed image batch** ([N-NEW] images) with the frozen
   configuration — the system's first production run. Output: candidate
   detections for human confirmation, ordered most-likely-first.
2. **Review app** ingests those detections; confirmations and corrections
   feed back into training (the cross-checking loop of Section 1, made
   routine).
3. **[OPTIONAL: denser sampling adoption per Section 2, if recommended]**

---

*Appendix (available on request): full threshold sweep tables for each model
and the ensemble; per-turtle miss lists; run-configuration archives
(model versions, training data checksums, thresholds) for every result above.*
