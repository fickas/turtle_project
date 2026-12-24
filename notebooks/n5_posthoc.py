# ============================================================================
# N5 - POST-HOC ANALYSIS   (pipeline notebook 5 of 6; see PIPELINE.md)
#
# Runs AFTER the release ritual. Reads the frozen generation and explains it
# at the frozen threshold; then drives the adjudication loop:
#
#   CELL 4   FP report -> contact sheet + queue + APP INGEST FILES
#            (run the review app on those frames, export both csvs)
#   CELL 4.5 reads the app's verdicts -> actual FPs, corrected precision,
#            and the ledger-append file for confirmed new animals
#   CELL 5   hard-negative pool - GATED on the verdicts, so no unadjudicated
#            near-threshold candidate (possibly a turtle) trains as junk
#
# Writes analysis artifacts only, into instruments/<GEN>/posthoc/. The one
# exception is the explicit, flag-gated ledger append in CELL 4.5.
#
# Cells: 1 config | 2 scores+GT | 3 FN report | 4 FP report + app export |
#        4.5 verdicts back in | 5 gated hard negatives | 6 summary
# ============================================================================

# %% ===== CELL 1: config =====================================================
import os, glob, json

BASE = "/content/drive/MyDrive/salt_marsh/turtles/from_mass"
GEN  = "r3"
TRAIN_FRAME_SET = "labeled130"

reg = json.load(open(f"{BASE}/instruments/registry.json"))[GEN]
assert reg.get("frozen"), f"{GEN} is not frozen - run N4's release cell first"
T_ENS    = reg["T_ENS"]
UNIV_TAG = reg["universes"][TRAIN_FRAME_SET]
UNIV_DIR = f"{BASE}/universes/{UNIV_TAG}"
PROBE_RUN = f"{BASE}/runs/{reg['probe_run']}"
CNN_RUN   = f"{BASE}/runs/{reg['cnn_run']}"
REFS_NPZ  = f"{BASE}/{reg['refs']}"
GT_CSV    = f"{BASE}/training_v3/gt_v3_points.csv"
IMG_DIRS = (sorted(glob.glob(f"{BASE}/images/*")) +      # new store first
            [f"{BASE}/labeled-images/raw_images",         # legacy fallback
             f"{BASE}/non_turtles", f"{BASE}/unreviewed"])
OUT = f"{BASE}/instruments/{GEN}/posthoc"
os.makedirs(OUT, exist_ok=True)
print(f"{GEN} frozen at T_ENS={T_ENS} | universe {UNIV_TAG}")

# %% ===== CELL 2: scores, boxes, ground truth ================================
import numpy as np, csv, re

zp = np.load(f"{PROBE_RUN}/oof_scores.npz", allow_pickle=True)
zc = np.load(f"{CNN_RUN}/oof_scores.npz",  allow_pickle=True)
assert (zp["stem"] == zc["stem"]).all() and (zp["y"] == zc["y"]).all()
zr = np.load(REFS_NPZ, allow_pickle=True)
def quant(ref, x): return np.searchsorted(ref, x, side="right") / len(ref)
q_prb = quant(np.sort(zr["probe_ref"]), zp["s"])
q_inc = quant(np.sort(zr["inception_ref"]), zc["s"])
s_ens = 0.5 * (q_prb + q_inc)
y = zp["y"]

man = list(csv.DictReader(open(f"{UNIV_DIR}/train_manifest-default.csv")))
idx_of = {}
k = 0
for r in man:
    if int(r["label"]) == -1: continue
    idx_of[(r["stem"], int(r["row"]))] = k
    k += 1
assert k == len(y)

eval92 = sorted(os.path.splitext(os.path.basename(p))[0] for p in
    glob.glob(f"{BASE}/production_store/eval-v3-2026-09/frames/*.npz"))
eval92 = [st for st in eval92 if st not in {"P0380046", "P0420640"}]
pcode = lambda n: (re.match(r"(P\d+)", os.path.splitext(os.path.basename(n))[0])
                   or [None, n])[1]
gt = {}
with open(GT_CSV, newline="") as f:
    for r in csv.DictReader(f):
        gt.setdefault(pcode(r["image_name"]), []).append(
            (float(r["x"]), float(r["y"])))
U = {st: np.load(f"{UNIV_DIR}/frames/{st}.npz") for st in eval92}

def tp_at(T):
    """above-T candidates whose bbox contains a GT point, over eval92"""
    tp = 0
    for st in eval92:
        B, pts = U[st]["bbox"], gt.get(st, [])
        for j in range(len(B)):
            idx = idx_of.get((st, j))
            if idx is None or s_ens[idx] < T: continue
            x0, y0, x1, y1 = B[j]
            if any(x0 <= x <= x1 and y0 <= yy <= y1 for x, yy in pts): tp += 1
    return tp
print(f"loaded {len(eval92)} eval frames, "
      f"{sum(len(gt.get(st, [])) for st in eval92)} animals")

# %% ===== CELL 3: false-negative report ======================================
fn_rows = []
for st in eval92:
    B = U[st]["bbox"]
    for pi, (x, yy) in enumerate(gt.get(st, [])):
        best = None
        for j in range(len(B)):
            x0, y0, x1, y1 = B[j]
            if not (x0 <= x <= x1 and y0 <= yy <= y1): continue
            idx = idx_of.get((st, j))
            if idx is None: continue
            cand = (s_ens[idx], q_prb[idx], q_inc[idx], j)
            if best is None or cand[0] > best[0]: best = cand
        if best is not None and best[0] >= T_ENS: continue
        if best is None:
            fn_rows.append((st, pi, x, yy, None, None, None, "NOT_PROPOSED"))
        else:
            s, qp, qi, j = best
            cause = "CNN_DRAG" if (qp >= 0.95 and qi <= 0.60) else \
                    "NEAR_MISS" if (T_ENS - s) <= 0.01 else "SCORED_LOW"
            fn_rows.append((st, pi, x, yy, s, qp, qi, cause))
from collections import Counter
print(f"misses at T={T_ENS}: {len(fn_rows)}")
for cause, n in Counter(r[7] for r in fn_rows).most_common():
    print(f"  {cause:13s} {n}")
print(f"\n{'frame':12s}{'pt':>3} {'s_ens':>7} {'q_prb':>6} {'q_inc':>6}  cause")
for st, pi, x, yy, s, qp, qi, c in sorted(fn_rows, key=lambda r: r[7]):
    ss = f"{s:7.4f} {qp:6.3f} {qi:6.3f}" if s is not None else " " * 21
    print(f"{st:12s}{pi:3d} {ss}  {c}  ({x:.0f},{yy:.0f})")
with open(f"{OUT}/false_negatives.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["stem", "pt", "x", "y", "s_ens", "q_prb", "q_inc", "cause"])
    w.writerows(fn_rows)

# %% ===== CELL 4: FP report + contact sheet + queue + APP INGEST ============
# Ends by writing review_frames/{stem}_boxes.json for every frame carrying a
# suspect: ALL scored candidates on the frame, score = frozen ensemble,
# hit = score >= T_ENS, and mask_id = THE UNIVERSE ROW (the join key the
# verdicts come back on). Run the review app (image folder -> the folder
# holding the JPEGs; detections folder -> review_frames/), resolve each
# frame, then Export verdicts AND Export points into instruments/<GEN>/
# posthoc/ before CELL 4.5.
import matplotlib.pyplot as plt
import json

fp_rows = []
for st in eval92:
    z = U[st]; B = z["bbox"]
    pts = gt.get(st, [])
    for j in range(len(B)):
        idx = idx_of.get((st, j))
        if idx is None or s_ens[idx] < T_ENS: continue
        x0, y0, x1, y1 = B[j]
        if any(x0 <= x <= x1 and y0 <= yy <= y1 for x, yy in pts): continue
        fp_rows.append((st, j, float(z["cx"][j]), float(z["cy"][j]),
                        float(s_ens[idx]), float(q_prb[idx]),
                        float(q_inc[idx]), "empty" if not pts else "turtle"))
fp_rows.sort(key=lambda r: -r[4])
print(f"false positives at T={T_ENS}: {len(fp_rows)} "
      f"({sum(1 for r in fp_rows if r[7]=='turtle')} on turtle frames, "
      f"{sum(1 for r in fp_rows if r[7]=='empty')} on empty frames)")

if fp_rows:
    n = len(fp_rows); cols = min(6, n); rows_n = -(-n // cols)
    fig, axes = plt.subplots(rows_n, cols, figsize=(3*cols, 3.4*rows_n),
                             squeeze=False)
    for a in axes.flat: a.axis("off")
    for k2, (st, j, cx, cy, s, qp, qi, ft) in enumerate(fp_rows):
        ax = axes[k2 // cols][k2 % cols]
        ax.imshow(U[st]["crop"][j]); ax.axis("off")
        ax.set_title(f"{st} r{j}\n{s:.4f} p{qp:.2f}/c{qi:.2f} [{ft}]",
                     fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fp_sheet.png", dpi=110, bbox_inches="tight")
    plt.show()
with open(f"{OUT}/adjudication_queue.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["stem", "row", "cx", "cy", "s_ens", "q_prb", "q_inc",
                "frame_type"])
    w.writerows(fp_rows)

REVIEW_DIR = f"{OUT}/review_frames"
os.makedirs(REVIEW_DIR, exist_ok=True)
def find_img(st):
    for d in IMG_DIRS:
        h = glob.glob(f"{d}/{st}*.JPG") + glob.glob(f"{d}/{st}*.jpg")
        if h: return h[0]
    return ""
fp_stems = sorted({r[0] for r in fp_rows})
for st in fp_stems:
    z = U[st]
    boxes = []
    for j in range(len(z["bbox"])):
        idx = idx_of.get((st, j))
        if idx is None: continue          # ambiguous-ring rows are unscored
        s = float(s_ens[idx])
        boxes.append(dict(mask_id=int(j),  # = universe row, the join key
                          bbox=[int(v) for v in z["bbox"][j]],
                          score=round(s, 4), hit=bool(s >= T_ENS), label=None))
    json.dump(dict(image_name=f"{st}.JPG", image_path=find_img(st),
                   writer=f"posthoc-{GEN}", t_ens=T_ENS, boxes=boxes),
              open(f"{REVIEW_DIR}/{st}_boxes.json", "w"), indent=1)
print(f"\napp ingest written: {REVIEW_DIR} ({len(fp_stems)} frames)")
print("NOW: open the review app; step 1 -> the images folder (the parent "
      "folder works, it recurses); step 2 -> review_frames/. Resolve each "
      "frame (click turtles, right-click junk, space). Export verdicts AND "
      f"points into {OUT}/ , then run the next cell.")

# %% ===== CELL 4.5: verdicts back in -> actual FPs, corrected precision ====
import csv, os

VERDICTS_CSV = f"{OUT}/verdicts_review.csv"
POINTS_CSV   = f"{OUT}/points_review.csv"
assert os.path.exists(VERDICTS_CSV), \
    f"no {VERDICTS_CSV} - run the review app and export verdicts first"

verd = {}
for r in csv.DictReader(open(VERDICTS_CSV)):
    if r["mask_id"] == "": continue
    verd[(pcode(r["image_name"]), int(r["mask_id"]))] = r["verdict"]

queue = list(csv.DictReader(open(f"{OUT}/adjudication_queue.csv")))
queue_verdicts = {}
for r in queue:
    key = (r["stem"], int(r["row"]))
    queue_verdicts[key] = verd.get(key, "missing")
n_conf = sum(1 for v in queue_verdicts.values() if v == "confirmed")
n_dism = sum(1 for v in queue_verdicts.values() if v == "dismissed")
n_open = len(queue) - n_conf - n_dism
print(f"adjudicated {len(queue)} flagged detections: "
      f"{n_conf} turtles, {n_dism} junk, {n_open} unresolved")
assert n_open == 0, "unresolved flags remain - finish the review first"

tp = tp_at(T_ENS)
prec_reported  = tp / (tp + len(queue))
prec_corrected = (tp + n_conf) / (tp + len(queue))
print(f"precision at T={T_ENS}: reported {prec_reported:.3f} -> "
      f"after adjudication {prec_corrected:.3f}")

# new animals -> ledger-append file (assisted provenance: train, never
# blind-evaluate). A clicked point counts as new if no ledger point lies
# within DUP_PX of it on that frame.
DUP_PX = 20
new_pts = []
if os.path.exists(POINTS_CSV):
    for r in csv.DictReader(open(POINTS_CSV)):
        if r["gt_x"] == "": continue
        st = pcode(r["image_name"])
        x, yy = float(r["gt_x"]), float(r["gt_y"])
        if any((x-a)**2 + (yy-b)**2 < DUP_PX**2 for a, b in gt.get(st, [])):
            continue
        new_pts.append((f"{st}.JPG", int(round(x)), int(round(yy)),
                        f"posthoc-{GEN}-adjudication", "assisted", st[:4]))
    print(f"new animals (no ledger point within {DUP_PX}px): {len(new_pts)}")
    for row in new_pts: print("  ", row[0], (row[1], row[2]))
else:
    print("no points_review.csv - export points from the app to capture "
          "confirmed animals' coordinates")

APPEND_PATH = f"{OUT}/ledger_append_candidates.csv"
with open(APPEND_PATH, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image_name", "x", "y", "origin", "source", "flight"])
    w.writerows(new_pts)
print(f"append file written: {APPEND_PATH}")

APPLY_APPEND = False     # set True and rerun to append to the ledger
if APPLY_APPEND and new_pts:
    import shutil, time
    bak = GT_CSV.replace(".csv", f".bak-{time.strftime('%Y%m%d-%H%M')}.csv")
    shutil.copy2(GT_CSV, bak)
    with open(GT_CSV, "a", newline="") as f:
        csv.writer(f).writerows(new_pts)
    print(f"APPENDED {len(new_pts)} rows to ledger (backup: {bak}). "
          f"Rebuild the training manifest before the next generation trains.")

# %% ===== CELL 5: hard-negative pool (GATED on adjudication) ================
# Refuses to run before CELL 4.5: a near-threshold "negative" that is really
# a turtle must never enter training as a hard negative (label poisoning).
assert "queue_verdicts" in dir(), "run CELL 4.5 first (verdicts gate)"
turtle_rows = {k for k, v in queue_verdicts.items() if v == "confirmed"}

HARD_FLOOR = T_ENS - 0.05
hard = []
for r in man:
    if int(r["label"]) != 0: continue
    key = (r["stem"], int(r["row"]))
    if key in turtle_rows: continue           # adjudicated turtle - excluded
    idx = idx_of.get(key)
    if idx is not None and s_ens[idx] >= HARD_FLOOR:
        hard.append((key[0], key[1], float(s_ens[idx])))
hard.sort(key=lambda t: -t[2])
with open(f"{OUT}/hard_negatives.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["stem", "row", "s_ens"])
    w.writerows(hard)
print(f"hard negatives (s_ens >= {HARD_FLOOR:.4f}, adjudicated turtles "
      f"excluded): {len(hard)} -> {OUT}/hard_negatives.csv")

# %% ===== CELL 6: summary json ==============================================
import time
summary = dict(
    gen=GEN, T_ENS=T_ENS, universe=UNIV_TAG,
    misses=len(fn_rows),
    miss_causes={c: n for c, n in Counter(r[7] for r in fn_rows).items()},
    flagged_detections=len(queue),
    adjudicated_turtles=n_conf, adjudicated_junk=n_dism,
    precision_reported=round(prec_reported, 4),
    precision_after_adjudication=round(prec_corrected, 4),
    new_ledger_points=len(new_pts),
    hard_negatives=len(hard),
    written=time.strftime("%Y-%m-%d %H:%M"))
json.dump(summary, open(f"{OUT}/posthoc_report.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print(f"\nN5 complete. If points were appended, the next generation starts "
      f"at N2 with a rebuilt manifest. N6 certifies the frozen instrument.")
