# Terrapin Detection Pipeline — Results on Verified Ground Truth and the Operating-Threshold Decision

**Prepared by:** [NAME], Hop Skip Technologies
**Date:** [DATE]
**Status:** Results below are from the [DATE-OF-FINAL-RUN] evaluation on the
fully verified ground truth. All numbers are cross-validated (every score
comes from a model that never trained on that image) and reproducible from
archived run configurations.

---

## Summary

Following the August 12 review, we re-verified every turtle annotation in the
survey imagery, added a second detection model, and combined the two models
into an ensemble. The headline result: at the recommended operating point the
system shows **[PRECISION]** precision — roughly [9] of every [10] boxes it
draws contain a turtle — while flagging **[N-CLEAN]/[N-EMPTY]** turtle-free
images with zero boxes. This directly addresses the false-positive
("empty-frame multiplier") concern raised at the review.

The system's misses are not random: they concentrate almost entirely in
turtles that the human reviewer independently flagged as marginal (barely
visible, submerged, or camouflaged) during blind verification. On clearly
visible turtles, the system finds **[UNFLAGGED-RECALL]%**.

One decision is needed from the team: **the operating threshold** (Section 3).
It will then be frozen so that counts are comparable across flights and years.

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

Two findings from the verification process itself are worth the team's
attention:

1. **Label errors, not model weakness, drove much of the earlier poor
   performance.** After correcting duplicated and disputed annotations, the
   original CLIP-based scorer performed far better than previously reported.
2. **The model found turtles the human review missed.** Auditing the
   system's highest-confidence "false positives" revealed [N-FOUND] genuine
   turtles absent from the ground truth, including [N-455] on an image
   previously classified as empty. These were confirmed at full resolution
   and added (recorded as model-assisted annotations, kept distinguishable
   from blind annotations). This is the human-and-model
   cross-checking loop working as intended.

> **[IMAGE: FP-audit example — a model-found turtle, before/after
> annotation]** `[DROPBOX-LINK-1]`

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

---

## 3. The threshold decision (team input needed)

Stage 2 assigns each candidate box a score from the two-model ensemble.
The **threshold** — the score above which a box is shown to a reviewer — is
a policy choice that trades how many turtles are found against how much junk
a reviewer must dismiss. It belongs to the team, not to the software.

How to read the table: each row is one possible threshold setting.
*Precision* = fraction of shown boxes that are real turtles. *Recall (boxed)*
= fraction of boxed turtles found; *Recall (all)* = fraction of ALL verified
turtles found (i.e., including the never-boxed misses from Section 2).
*Clean empties* = turtle-free images with zero boxes.

| Setting | Precision | Recall (boxed) | Recall (all) | Clean empties | Boxes/image (median) |
|---|---|---|---|---|---|
| A (recall-leaning) | [P-A] | [RB-A] | [RA-A] | [CE-A] | [BX-A] |
| **B (recommended)** | **[P-B]** | **[RB-B]** | **[RA-B]** | **[CE-B]** | **[BX-B]** |
| C (precision-leaning) | [P-C] | [RB-C] | [RA-C] | [CE-C] | [BX-C] |
| D (near-zero junk) | [P-D] | [RB-D] | [RA-D] | [CE-D] | [BX-D] |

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
