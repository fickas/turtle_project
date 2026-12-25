# Terrapin aerial survey pipeline

Code for an AI-assisted drone survey instrument for diamondback terrapins
(*Malaclemys terrapin*) in salt marsh habitat, developed by Hop Skip
Technologies with the Massachusetts Division of Fisheries & Wildlife. The
pipeline proposes candidate objects in drone frames with SAM, scores each
candidate with an ensemble of two learned scorers, and hands
above-threshold detections to human reviewers, who own the final count.
The frozen instrument provides a standardized relative-abundance index
across repeated surveys.

## How the pipeline is organized

Six numbered notebooks form one generation of the instrument, run in
order. Each notebook reads versioned artifacts the previous one wrote;
`instruments/registry.json` wires a generation's parts together and is
the only thing the production notebook trusts.

| Notebook | Role |
|---|---|
| `n1_propose.py` | SAM over frames (raw layer, keyed by SAM config tag) and post-processing into a candidate universe (keyed by raw tag + knobs). Two independent layers: raw is expensive and rare, universes are cheap replays. |
| `n2_train_probe.py` | CLIP embeddings + logistic probe on the training manifest; grouped out-of-fold scores; stamped bundle. |
| `n3_train_cnn.py` | Inception-v3 fine-tune on the same manifest (fixed epochs, no best-epoch selection); 5-fold OOF pass; stamped bundle. |
| `n4_calibrate_combine.py` | Quantile calibration references from OOF scores; ensemble = mean of quantiles; the leakage-free end-to-end evaluation (every candidate scored by a fold model that never saw its frame); the release ritual that freezes the threshold and writes the registry. |
| `n5_posthoc.py` | Explains the frozen generation: per-miss causes, false-positive adjudication loop (via the review app), hard-negative pool for the next generation. |
| `n6_apply_certify.py` | Sha-checked certification of the exact frozen artifact (in-sample deployment check, never reported as performance), the out-of-sample empty-frame FP audit, and the production scorer for new survey frames. |

Two lab notebooks support experimentation without touching the frozen
instrument. Adoption of any experimental finding flows through N1 and the
registry, never directly from a lab.

| Notebook | Role |
|---|---|
| `n15_proposal_lab.py` | Proposal-stage experiments: coverage funnel, loss taxonomy, knob grids, SAM-config candidates (minted into the shared raw layer), cross-cache diffs. |
| `n35_scorer_lab.py` | Scorer experiments against the "drag" family: recipe deltas (loss, weighting, augmentation, freeze depth, crop) through fixed grouped-OOF machinery. |

Every experiment appends one JSON line to `experiments.jsonl` (shared
across labs); the history viewer in `n15_proposal_lab.py` renders it.

## Evaluation discipline

Three kinds of numbers, never interchanged:

- **Evaluation** — grouped out-of-fold, end-to-end, on blind-verified
  ground truth only. The reported performance estimate.
- **Certification** — the exact frozen artifact run in-sample; a
  deployment and regression check. The gap between certification and
  evaluation is the measured in-sample optimism.
- **Field validation** — production runs on frames no model has seen,
  with human adjudication of every flagged detection.

Standing rule: train on assisted labels, evaluate only on blind ones.
Ground truth is an append-only point ledger; model-found animals enter it
with assisted provenance and never inflate a blind evaluation.

## Data layout (not in this repo)

The notebooks expect a base folder (Google Drive in our use) holding:
`raw/<sam-tag>/` (cached SAM masks), `universes/<tag>/` (candidate
stores), `runs/` (stamped model bundles), `instruments/` (registry,
calibration references, certification, post-hoc reports),
`production_store/` (scored survey runs), the ground-truth ledger, and
imagery. Imagery and ground truth are available on request pending
agency approval.

## New flight checklist

When a new survey's imagery arrives: run `tools/ingest_flight.py`
(copies frames into `images/<flight>/` with canonical names, registers
them as unreviewed in `frame_status.csv`, and audits flight altitude
against the instrument's calibrated regime); score the flight with the
apply section of `n6_apply_certify.py` (`FLIGHT = "<name>"`); review
every frame in the app; verdicts update the register and confirmed
animals append to the ledger with assisted provenance. The count is the
human-verified detections at the frozen threshold - the instrument is
never retrained mid-comparison.

## Review app

`app/terrapin_review.html` is a standalone, offline review tool: it loads
a folder of frames and a folder of per-frame detection JSONs, reviewers
click animals and dismiss junk boxes, and it exports point labels and
per-candidate verdicts as CSV. Nothing leaves the machine.

## Requirements

Developed on Colab (A100 for SAM and CNN training; everything else runs
on CPU). Python packages: torch/torchvision, transformers, scikit-learn,
segment-anything, opencv-python, joblib, pyyaml. The `.py` files use
the percent cell format: paste cells into a notebook, open directly in
Colab, or convert with `jupytext --to ipynb`.

## Status

Generation r3 is frozen and certified (December 2026). A methods
manuscript is in preparation. See `PIPELINE.md` for the full data
contracts and `docs/lab_notes.md` for open experimental threads.
