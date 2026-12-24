# Terrapin Pipeline Map

Reference for the reorganized pipeline. One notebook per stage; every edge
between notebooks is a versioned file on Drive, never a kernel variable.
Drop this file at the top of the turtles folder and keep it current.

Last updated: 2026-12-18 (round 3 in progress).

---

## The six notebooks

**N1 - Propose.** Two independent layers on different clocks.
- RAW layer (expensive, rare): SAM only. The cache directory is named by a
  tag derived from the SAM parameters (`raw/<sam_tag>/`), so changing a SAM
  knob creates a new cache and can never touch an old one. Uncompressed
  RLE, one .npy per frame, saved before any filtering.
- UNIVERSE layer (cheap, frequent): band + dedup + crop extraction, replayed
  from a raw cache. Each universe is named by raw tag plus its own knobs
  (`universes/<sam_tag>__a<min>-<max>_d<dedup>_s<side>/`) and its
  `universe.json` records both. Many universes per raw cache.
- Rule: the universe layer only ever reads the raw cache. It can never
  trigger SAM. Knob experiments = rerun the universe cells only.

**N2 - Train probe.** CLIP embeddings of universe crops; logistic probe fit
on the training manifest; out-of-fold scores.
- Inputs: universe store (N1), training manifest (N5), ledger labels.
- Outputs: stamped probe bundle (probe.joblib + config.resolved.yaml +
  sha256) and its OOF score array.

**N3 - Train CNN.** Inception fine-tune (frozen through Mixed_6e) on the
same manifest.
- Inputs: same as N2.
- Outputs: stamped CNN bundle + OOF score array.

**N4 - Calibrate and combine.** The release ritual.
- Inputs: both bundles' OOF arrays.
- Outputs: sorted quantile reference arrays (oof_references npz); the
  threshold json (OOF-table candidate, then full-frame validation, then
  FROZEN with `"frozen": true`); the complementarity analysis (where each
  scorer helps or hurts) as documentation of the ensemble.
- Ends by writing the instrument's entry in the registry (below).

**N5 - Post-hoc analysis.** Audits, contact sheets, loss taxonomies, knob
sweeps - everything exploratory. Reads anything; writes only into analysis
folders and, when a generation's lessons are settled, ONE product: the next
training manifest (crop references + labels) that N2/N3 consume. This is
the bootstrap loop made explicit: N5 closes generation k and opens k+1.

**N6 - Apply and certify.** The production notebook.
- Inputs: an instrument id; it resolves universe, bundles, references, and
  threshold from the registry and nothing else.
- Outputs: scored frame stores for deployment runs; the CERTIFICATION EXAM -
  the fixed printout (proposal coverage, own-candidate coverage, detected /
  recall, false detections split turtle/empty, precision, clean empty
  frames) computed identically for every generation. The exam never changes
  shape; that is what makes generations comparable.

---

## The registry

`instruments/registry.json` - one entry per certified instrument. N6 reads
only this. Example:

```json
{
  "v3": {
    "status": "frozen, certified 2026-09; the instrument the paper reports",
    "universe": "training_v3 store; pps96+L1, band 400-12000, dedup 30, crop 160",
    "probe_bundle": "runs/probe-v3-2026-09-24",
    "cnn_bundle": "runs/inception-v3-2026-09-24_3",
    "references": "training_v3/oof_references_v3.npz",
    "threshold": "training_v3/threshold_v3.json  (T_ENS_V3 = 0.9399, frozen)",
    "exam": "124/163 detected, precision 0.939, 38/42 clean empties"
  },
  "r3": {
    "status": "in progress",
    "universe": "universes/pps96-L1-iou60-st70-nms40-mra25__a360-12000_d15_s160 (det-merge 20 px at N6); raw cache adopted from training_v3/raw_rle_eval (92 eval frames, validated identical to v3 at (400,30))",
    "probe_bundle": "TBD - refit on r3 manifest",
    "cnn_bundle": "TBD - model 3, refit on r3 manifest",
    "references": "TBD - new OOF ritual",
    "threshold": "TBD - OOF table then full-frame validation",
    "exam": "TBD"
  }
}
```

---

## The label ledger

Ground truth is its own guarded store, separate from all six notebooks:
`gt_v3_points.csv` (250 points), `frame_status.csv`, `negatives_manifest.csv`.
Rules: append-only with timestamped backups; changes come from adjudication
or from an explicit repair cell (like the 2026-12-15 routing repair), never
as a side effect of an analysis cell; every repair verifies row counts
before and after.

## Standing guards (each one bought by a real incident)

1. Any shared json that a derivation cell could rewrite carries
   `"frozen": true`, and every writer checks the flag first (threshold
   clobber, three times).
2. Any stage that discards candidates saves its input first (the missing
   raw masks that cost a 5-hour SAM rerun).
3. Consumers assert what they expect: GT row counts, threshold value,
   output_mode, frame counts (each assert in the round-3 cells caught a
   real inconsistency on first contact).
4. Exam semantics are pinned: box containment for matching, and the metric
   definition is stated next to every coverage number (the 96-vs-91-vs-88
   percent confusion was three metrics wearing one name).

## Current state (2026-12-18)

- v3 is frozen and certified; the paper describes it; its notebooks are the
  archive and are not refactored.
- r3 universe is chosen (360/15 + det-merge) and its knob-only exam is
  measured: +3 detections, +5 false positives with frozen scorers - not
  shippable alone; its value is as the training universe for model 3.
- Next action: N5's output for generation r3 - the training manifest
  (recovered animals as new positives, new junk crossers as hard negatives),
  then N2/N3 refits, then the N4 ritual, then the N6 exam.
