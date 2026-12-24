# ============================================================================
# N2 - TRAIN PROBE   (pipeline notebook 2 of 6; see PIPELINE.md)
#
# CLIP embeddings of universe crops -> training manifest (from the ledger,
# or from N5 when a curated one exists) -> logistic probe fit -> grouped
# out-of-fold scores -> stamped bundle.
#
# Inputs : universes/<UNIV_TAG>/  (N1, with crops saved)
#          ledger: gt_v3_points.csv + frame_status.csv
#          optional: a curated manifest from N5 (TRAIN_MANIFEST override)
# Outputs: universes/<UNIV_TAG>/clip_emb/{stem}.npz        (embedding cache)
#          universes/<UNIV_TAG>/train_manifest-default.csv (if none given)
#          runs/probe-<GEN>-<date>/  probe.joblib, config.resolved.yaml,
#                                    oof_scores.npz
# Cells:
#   CELL 1: config
#   CELL 2: training manifest (ledger join; skipped if N5 manifest given)
#   CELL 3: CLIP environment + embedding cache
#   CELL 4: assemble X, y
#   CELL 5: grouped out-of-fold scores
#   CELL 6: final fit + stamp bundle
# ============================================================================

# %% ===== CELL 1: config =====================================================
import os, time

BASE     = "/content/drive/MyDrive/salt_marsh/turtles/from_mass"
GEN      = "r3"
import json
TRAIN_FRAME_SET = "labeled130"
REG = f"{BASE}/instruments/registry.json"
reg = json.load(open(REG))
assert TRAIN_FRAME_SET in reg.get(GEN, {}).get("universes", {}), \
    f"no {TRAIN_FRAME_SET} universe registered for {GEN} - run N1 first"
UNIV_TAG = reg[GEN]["universes"][TRAIN_FRAME_SET]
print(f"universe from registry: {UNIV_TAG}")
UNIV_DIR = f"{BASE}/universes/{UNIV_TAG}"
EMB_DIR  = f"{UNIV_DIR}/clip_emb"
RUN_ID   = f"probe-{GEN}-{time.strftime('%Y-%m-%d')}"
RUN_DIR  = f"{BASE}/runs/{RUN_ID}"
os.makedirs(EMB_DIR, exist_ok=True)

CLIP_ID   = "openai/clip-vit-large-patch14-336"   # v3's checkpoint; crops are
EMB_DIM   = 768                                   # upsampled not downsampled
PROBE_C   = 3.0          # chosen by grouped-OOF C sweep on labeled130
                         #   (2026-12-18: plateau 1.0-10.0, middle taken)
AMBIG_PX  = 40           # candidates this close to a GT point, but not
                         #   containing one, are excluded from training (-1)
N_FOLDS   = 5            # grouped by frame for the OOF pass

TRAIN_MANIFEST = None    # set to an N5 manifest path to override the default
GT_CSV   = f"{BASE}/training_v3/gt_v3_points.csv"
print(f"{RUN_ID}  on  {UNIV_TAG}")

# %% ===== CELL 2: training manifest (ledger join) ===========================
# Default labeling rule, recorded in the manifest header:
#   label 1  - candidate bbox contains a ground-truth point
#   label -1 - no point contained, but candidate center within AMBIG_PX of
#              one (too entangled to trust as a negative) -> excluded
#   label 0  - everything else on a ledger-labeled frame
# All frames in the universe are ledger-labeled by construction (eval frames
# exhaustively, production turtle frames by adjudication).
import numpy as np, csv, glob, re, os

pcode = lambda n: (re.match(r"(P\d+)", os.path.splitext(os.path.basename(n))[0])
                   or [None, n])[1]
gt = {}
with open(GT_CSV, newline="") as f:
    for r in csv.DictReader(f):
        gt.setdefault(pcode(r["image_name"]), []).append(
            (float(r["x"]), float(r["y"])))
n_gt_rows = sum(len(v) for v in gt.values())
assert n_gt_rows == 250, f"ledger has {n_gt_rows} points, expected 250"

if TRAIN_MANIFEST:
    MANIFEST_CSV = TRAIN_MANIFEST
    print(f"using curated manifest: {MANIFEST_CSV}")
else:
    MANIFEST_CSV = f"{UNIV_DIR}/train_manifest-default.csv"
    rows_out, n_pos = [], 0
    for p in sorted(glob.glob(f"{UNIV_DIR}/frames/*.npz")):
        st = os.path.splitext(os.path.basename(p))[0]
        z = np.load(p)
        pts = gt.get(st, [])
        B, CX, CY = z["bbox"], z["cx"], z["cy"]
        for j in range(len(B)):
            x0, y0, x1, y1 = B[j]
            if any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in pts):
                lab = 1
            elif any((CX[j]-x)**2 + (CY[j]-y)**2 < AMBIG_PX**2 for x, y in pts):
                lab = -1
            else:
                lab = 0
            rows_out.append((st, int(z["mask_id"][j]), j, lab))
        n_pos += sum(1 for r in rows_out[-len(B):] if r[3] == 1)
    with open(MANIFEST_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "mask_id", "row", "label"])
        w.writerows(rows_out)
    labs = np.array([r[3] for r in rows_out])
    print(f"default manifest: {len(rows_out)} candidates | "
          f"pos {int((labs==1).sum())}  neg {int((labs==0).sum())}  "
          f"excluded {int((labs==-1).sum())}")
    if (labs == 1).sum() < 200:
        print("WARNING: fewer than 200 positives - is the universe built "
              "over the full labeled frame set (labeled130)?")

# %% ===== CELL 3: CLIP environment + embedding cache ========================
import numpy as np, torch, glob, os
from transformers import CLIPModel, CLIPProcessor
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
clip_processor = CLIPProcessor.from_pretrained(CLIP_ID)
_shim = lambda o: o.pooler_output if hasattr(o, "pooler_output") else o

@torch.no_grad()
def embed_crops(crops, batch=64):
    out = np.zeros((len(crops), EMB_DIM), np.float32)
    for i in range(0, len(crops), batch):
        ims = [Image.fromarray(c) for c in crops[i:i+batch]]
        inp = clip_processor(images=ims, return_tensors="pt").to(device)
        f = _shim(clip_model.get_image_features(**inp))
        f = torch.nn.functional.normalize(f, dim=-1)
        out[i:i+len(ims)] = f.cpu().numpy()
    return out

for k, p in enumerate(sorted(glob.glob(f"{UNIV_DIR}/frames/*.npz")), 1):
    st = os.path.splitext(os.path.basename(p))[0]
    out = f"{EMB_DIR}/{st}.npz"
    if os.path.exists(out):
        continue
    z = np.load(p)
    assert "crop" in z, f"{st}: universe saved without crops (SAVE_CROPS)"
    E = embed_crops(list(z["crop"])) if len(z["mask_id"]) else \
        np.zeros((0, EMB_DIM), np.float32)
    np.savez_compressed(out, emb=E, mask_id=z["mask_id"])
    if k % 10 == 0:
        print(f"[{k}] embedded through {st}")
print("embedding cache complete")

# %% ===== CELL 4: assemble X, y =============================================
import numpy as np, csv

man = list(csv.DictReader(open(MANIFEST_CSV)))
emb_by_stem = {}
X, y, groups = [], [], []
for r in man:
    lab = int(r["label"])
    if lab == -1:
        continue
    st = r["stem"]
    if st not in emb_by_stem:
        emb_by_stem[st] = np.load(f"{EMB_DIR}/{st}.npz")["emb"]
    X.append(emb_by_stem[st][int(r["row"])])
    y.append(lab)
    groups.append(st)
X, y, groups = np.array(X), np.array(y), np.array(groups)
print(f"training matrix: {X.shape}, positives {int(y.sum())}, "
      f"frames {len(set(groups))}")

# %% ===== CELL 5: grouped out-of-fold scores ================================
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import numpy as np

oof = np.zeros(len(y), np.float32)
for tr, te in GroupKFold(N_FOLDS).split(X, y, groups):
    m = LogisticRegression(C=PROBE_C, max_iter=5000,
                           class_weight="balanced").fit(X[tr], y[tr])
    oof[te] = m.predict_proba(X[te])[:, 1]
print(f"OOF AUC: {roc_auc_score(y, oof):.4f}")
print(f"positives  - median {np.median(oof[y==1]):.4f}, "
      f"10th pct {np.percentile(oof[y==1], 10):.4f}")
print(f"negatives  - median {np.median(oof[y==0]):.4f}, "
      f"99th pct {np.percentile(oof[y==0], 99):.4f}")

# %% ===== CELL 6: final fit + stamp bundle ==================================
import joblib, hashlib, json, os, time
import yaml
from sklearn.linear_model import LogisticRegression

os.makedirs(RUN_DIR, exist_ok=True)
probe = LogisticRegression(C=PROBE_C, max_iter=5000,
                           class_weight="balanced").fit(X, y)
art = f"{RUN_DIR}/probe.joblib"
joblib.dump(probe, art)
sha = hashlib.sha256(open(art, "rb").read()).hexdigest()
np.savez_compressed(f"{RUN_DIR}/oof_scores.npz",
                    s=oof, y=y, stem=groups.astype("U16"))
cfg = dict(
    run=dict(id=RUN_ID, note=f"gen-{GEN} probe refit on {UNIV_TAG}",
             written=time.strftime("%Y-%m-%d %H:%M")),
    tags=dict(score_tag=f"{RUN_ID}", sam_tag=UNIV_TAG.split("__")[0],
              univ_tag=UNIV_TAG),
    clip=dict(model_id=CLIP_ID, embedding_dim=EMB_DIM,
              normalize_embeddings=True),
    probe=dict(C=PROBE_C, class_weight="balanced", max_iter=5000,
               artifact_sha256=sha, n_train=int(len(y)),
               n_pos=int(y.sum()), oof_auc=float(roc_auc_score(y, oof))),
    crop=dict(side_px=int(UNIV_TAG.split("_s")[-1]),
              centering="bbox_center"),
    manifest=os.path.basename(MANIFEST_CSV), ambig_px=AMBIG_PX,
    folds=N_FOLDS)
with open(f"{RUN_DIR}/config.resolved.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(f"stamped: {RUN_DIR}")
print(f"  probe.joblib sha256 {sha[:16]}...")
print(f"\nN2 complete. N3 (CNN) uses the same manifest; N4 consumes "
      f"{RUN_ID}/oof_scores.npz.")
