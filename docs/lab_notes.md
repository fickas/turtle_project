# Lab notes

Dated notes from experimental sessions. The machine-readable record is
`experiments.jsonl` in the data tree; these notes carry the reasoning.

## 2026-12-22 — proposal lab: first real experiment

### Phase A — validation
The digest/replay machinery reproduced every December reference exactly:

- Funnel at (400, 30): RAW **159/163**, KEPT-box **148**, KEPT-mask **144**
- Funnel at (360, 15): KEPT-box **150**
- A/B diff (400, 30) → (360, 15): **+3 gains, zero losses**
- Taxonomy named the known **13 unreachables**

The lab is certified.

### Phase B — pps128 candidate (loss_panel = 6 loss frames + 6 controls)
**B gains 7, B loses 2; candidate load 262/frame vs 209 (+25%). SAM cost
~1.8x per frame.**

The gains are 7 of the 13 proposal-stage unreachables, all aggregation
animals: P0380328 pt2, P0380483 pt3, P0380509 pt3 + pt9, P0380510 pt0,
P0380525 pt8 + pt15. The controls showed zero churn.

The 2 casualties were diagnosed and are **not fixable by knobs**:

- **P0380483 pt0** — its animal-scale mask does not exist at pps128
  (only cover is an 846k-px background mask)
- **P0380510 pt11** — never proposed at all

Denser grids reshuffle proposals; a previously covered (even detected)
animal can lose its mask.

### Options for generation 4's proposal stage (decision deferred)
1. **Stay pps96.** The 13 stay lost; recall gains come from scorers only.
2. **Adopt pps128 alone.** Net +5 on the panel, but the casualties were
   invisible until measured — gate on a full eval92 cross-diff (~7 GPU-h
   backfill of the remaining 80 frames) to count casualties frame-wide.
3. **Union universe (96 ∪ 128, dedup across).** +7/−0 by construction.
   One-time backfill over the labeled corpus is cheap (~10–15 GPU-h);
   the real cost is recurring: both passes on every future survey frame
   (~13 min/frame, ~100 GPU-h per 470-frame survey vs ~35).

### Preferred direction — two-tier escalation (not yet built)
Production runs pps96 everywhere; a checker on the pps96 output flags
suspicious frames; only flagged frames get a pps128 pass. Suspicion
signals: clustered above-T hits (animals 27–66 px apart), near-threshold
crowding, anomalously low raw mask count. Validation is free: sweep the
rule against the 6 known loss frames (must flag 6/6) and the other 136
labeled frames (the escalation budget). If adopted, the checker rule is
part of the frozen instrument, recorded in the universe manifest.

## 2026-12-22 — scorer lab: experiment 0 (ensemble weights)
The weight sweep over frozen OOF scores was flat: panel rescues **zero at
every weight** (0.50–0.80), recall 0.681–0.693, with clean-empty erosion
at high probe weights. Conclusion: the CNN drag is not a combiner
artifact; the CNN's raw scores must change. The equal-weight mean stands.
Next: training experiments (flag weighting / focal / photometric aug).
