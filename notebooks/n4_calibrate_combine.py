# ============================================================================
# N4 - CALIBRATE + COMBINE   (pipeline notebook 4 of 6; see PIPELINE.md)
#
# No training happens here. This notebook:
#   1. aligns the probe and CNN out-of-fold scores (same manifest, same order)
#   2. builds the frozen quantile calibration references
#   3. computes the LEAKAGE-FREE end-to-end numbers on eval92 (every
#      candidate scored by a fold model that never saw its frame) and prints
#      the threshold sweep table - the paper's performance estimate
#   4. freezes the chosen threshold and writes the generation's registry
#      entry - the release ritual. N6 reads only what this cell writes.
#
# Cells:
#   CELL 1: config
#   CELL 2: align OOF scores + build calibration references
#   CELL 3: end-to-end OOF evaluation on eval92 (threshold sweep)
#   CELL 4: freeze threshold + write registry   (run ONLY after the team
#           picks the operating row - this is the release ritual)
# ============================================================================

# %% ===== CELL 1: config =====================================================
import os, glob, json, time

BASE = "/content/drive/MyDrive/salt_marsh/turtles/from_mass"
GEN  = "r3"
TRAIN_FRAME_SET = "labeled130"

reg = json.load(open(f"{BASE}/instruments/registry.json"))
UNIV_TAG = reg[GEN]["universes"][TRAIN_FRAME_SET]
UNIV_DIR = f"{BASE}/universes/{UNIV_TAG}"

def latest(pat):
    hits = sorted(glob.glob(pat))
    assert hits, f"nothing matches {pat}"
    return hits[-1]

PROBE_RUN = latest(f"{BASE}/runs/probe-{GEN}-*")
CNN_RUN   = latest(f"{BASE}/runs/cnn-{GEN}-*")
GT_CSV    = f"{BASE}/training_v3/gt_v3_points.csv"
OUT_DIR   = f"{BASE}/instruments/{GEN}"
os.makedirs(OUT_DIR, exist_ok=True)
print(f"probe: {os.path.basename(PROBE_RUN)}\ncnn:   {os.path.basename(CNN_RUN)}")

# %% ===== CELL 2: align OOF scores + build calibration references ===========
import numpy as np

zp = np.load(f"{PROBE_RUN}/oof_scores.npz", allow_pickle=True)
zc = np.load(f"{CNN_RUN}/oof_scores.npz",  allow_pickle=True)
assert len(zp["s"]) == len(zc["s"]), "row counts differ - different manifests?"
assert (zp["stem"] == zc["stem"]).all(), "stem order differs - rebuild one"
assert (zp["y"] == zc["y"]).all(), "labels differ - different manifests?"
s_prb, s_inc = zp["s"].astype(np.float64), zc["s"].astype(np.float64)
y, stems_row = zp["y"], zp["stem"]
print(f"aligned: {len(y)} candidates, {int(y.sum())} positives")

probe_ref = np.sort(s_prb)          # frozen calibration references:
inception_ref = np.sort(s_inc)      # the OOF score distributions themselves

def quant(ref, x):
    return np.searchsorted(ref, x, side="right") / len(ref)

s_ens = 0.5 * (quant(probe_ref, s_prb) + quant(inception_ref, s_inc))

REFS_NPZ = f"{OUT_DIR}/oof_references_{GEN}.npz"
np.savez_compressed(REFS_NPZ, probe_ref=probe_ref,
                    inception_ref=inception_ref,
                    key=np.array([f"{GEN}-{time.strftime('%Y-%m-%d')}"]))
print(f"references written: {REFS_NPZ}")
from sklearn.metrics import roc_auc_score
print(f"ensemble OOF AUC: {roc_auc_score(y, s_ens):.4f}  "
      f"(probe {roc_auc_score(y, s_prb):.4f}, cnn {roc_auc_score(y, s_inc):.4f})")

# %% ===== CELL 3: end-to-end OOF evaluation on eval92 (threshold sweep) =====
# Every score here is out-of-fold, so no candidate is judged by a model that
# trained on its frame. Matching mirrors the certification exam: a GT animal
# is detected if an above-threshold candidate's bbox contains its point; an
# above-threshold candidate containing no point is a false positive.
# Limitation (state in methods): ambiguous-ring candidates (label -1) were
# excluded from training AND from this evaluation; N6's exam covers them.
import numpy as np, csv, glob, os, re

eval92 = sorted(os.path.splitext(os.path.basename(p))[0] for p in
    glob.glob(f"{BASE}/production_store/eval-v3-2026-09/frames/*.npz"))
eval92 = [st for st in eval92 if st not in {"P0380046", "P0420640"}]
assert len(eval92) == 92

pcode = lambda n: (re.match(r"(P\d+)", os.path.splitext(os.path.basename(n))[0])
                   or [None, n])[1]
gt = {}
with open(GT_CSV, newline="") as f:
    for r in csv.DictReader(f):
        gt.setdefault(pcode(r["image_name"]), []).append(
            (float(r["x"]), float(r["y"])))
pts_eval = {st: gt.get(st, []) for st in eval92}
n_animals = sum(len(v) for v in pts_eval.values())
empties = [st for st in eval92 if not pts_eval[st]]
print(f"eval92: {n_animals} animals on {92-len(empties)} turtle frames, "
      f"{len(empties)} empty frames")

man = list(csv.DictReader(open(f"{UNIV_DIR}/train_manifest-default.csv")))
scored_keys = {}            # (stem,row) -> index into the OOF arrays
k = 0
for r in man:
    if int(r["label"]) == -1:
        continue
    scored_keys[(r["stem"], int(r["row"]))] = k
    k += 1
assert k == len(y)

bbox_by_stem = {st: np.load(f"{UNIV_DIR}/frames/{st}.npz")["bbox"]
                for st in eval92}

def sweep_row(T):
    det_pts, tp, fp_t, fp_e = 0, 0, 0, 0
    clean = 0
    for st in eval92:
        B, pts = bbox_by_stem[st], pts_eval[st]
        hit_pts = set()
        n_fp = 0
        for j in range(len(B)):
            idx = scored_keys.get((st, j))
            if idx is None or s_ens[idx] < T:
                continue
            x0, y0, x1, y1 = B[j]
            owned = [i for i, (x, yy) in enumerate(pts)
                     if x0 <= x <= x1 and y0 <= yy <= y1]
            if owned:
                tp += 1; hit_pts.update(owned)
            else:
                n_fp += 1
        det_pts += len(hit_pts)
        if pts:
            fp_t += n_fp
        else:
            fp_e += n_fp
            clean += (n_fp == 0)
    prec = tp / max(1, tp + fp_t + fp_e)
    return det_pts, tp, fp_t, fp_e, prec, clean

print(f"\n{'T':>7} {'recall':>7} {'det':>5} {'FP t/e':>7} {'prec':>6} "
      f"{'clean':>7}")
for T in [0.90, 0.92, 0.9399, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.995]:
    d, tp, ft, fe, p, c = sweep_row(T)
    tag = "  <- v3's frozen T" if abs(T - 0.9399) < 1e-6 else ""
    print(f"{T:7.4f} {d/n_animals:7.3f} {d:5d} {ft:3d}/{fe:<3d} {p:6.3f} "
          f"{c:4d}/{len(empties)}{tag}")
print("\nFor reference, the deployed v3 instrument's IN-SAMPLE exam: "
      "recall 0.761 (124), FP 4/4, precision 0.935-0.939, clean 38/42.")

# %% ===== CELL 4: freeze threshold + write registry (THE RELEASE RITUAL) ====
# Run only after the operating row is chosen. Fill in T_ENS first.
import json, hashlib, time, os

T_ENS = None     # <- the chosen threshold from the sweep table
assert T_ENS is not None, "pick the operating threshold before releasing"

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

reg_path = f"{BASE}/instruments/registry.json"
reg = json.load(open(reg_path))
entry = reg.setdefault(GEN, {})
assert not entry.get("frozen"), f"{GEN} is already frozen - new gen instead"
entry.update(
    probe_run=os.path.basename(PROBE_RUN),
    probe_sha256=sha(f"{PROBE_RUN}/probe.joblib"),
    cnn_run=os.path.basename(CNN_RUN),
    cnn_sha256=sha(f"{CNN_RUN}/cnn.pt"),
    refs=os.path.relpath(REFS_NPZ, BASE),
    T_ENS=float(T_ENS),
    t_basis="OOF-quantile ensemble sweep on eval92, grouped 5-fold",
    frozen=True,
    released=time.strftime("%Y-%m-%d %H:%M"))
json.dump(reg, open(reg_path, "w"), indent=2)

# freeze the universe manifest this generation was built on
mpath = f"{UNIV_DIR}/universe.json"
m = json.load(open(mpath)); m["frozen"] = True
json.dump(m, open(mpath, "w"), indent=2)
print(json.dumps(reg[GEN], indent=2))
print(f"\n{GEN} RELEASED. N6 certifies from the registry alone.")
