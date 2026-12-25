# ============================================================================
# N1 - PROPOSE   (pipeline notebook 1 of 6; see PIPELINE.md)
#
# Two INDEPENDENT layers, each keyed by its own parameters:
#
#   RAW layer      SAM only. Expensive, run rarely. The cache directory is
#                  named by a tag derived from the SAM parameters, so a
#                  config change creates a new cache instead of touching an
#                  old one. raw/<sam_tag>/{stem}_rawmasks.npy
#
#   UNIVERSE layer post-processing only (band, dedup, crops). Cheap, run
#                  often. Each universe is named by raw tag + its own knobs
#                  and records both in its manifest. Many universes can be
#                  cut from one raw cache. universes/<univ_tag>/
#
# Cells:
#   CELL 1: raw config  (SAM parameters -> sam_tag)
#   CELL 2: frame set
#   CELL 3: SAM environment            (skip when nothing needs SAM)
#   CELL 4: raw pass                   (resumable; skips cached frames)
#   CELL 5: universe config  (post-processing knobs -> univ_tag)
#   CELL 6: build universe store
#   CELL 7: write universe.json
#
# N1 knows nothing about labels; the ledger joins in N2/N3/N5.
# ============================================================================

# %% ===== CELL 1: raw config =================================================
import os, glob

BASE     = "/content/drive/MyDrive/salt_marsh/turtles/clean_data"

# preflight: refuse to run against a missing or half-migrated installation
# (otherwise makedirs below would silently scaffold empty folders in the
# wrong place and the failure would surface two cells later, confusingly)
for _p, _why in [
        (f"{BASE}/frame_status.csv", "the review register"),
        (f"{BASE}/ledger/gt_points.csv", "the GT ledger"),
        (f"{BASE}/images", "the image store (images/<flight>/)"),
        (f"{BASE}/instruments", "the instruments folder")]:
    assert os.path.exists(_p), (
        f"clean_data installation incomplete: missing {_why} at {_p}\n"
        f"check that Drive is mounted and tools/migrate_to_clean_data "
        f"ran to PASS")
SAM_CKPT = f"{BASE}/sam_vit_h_4b8939.pth"
IMG_DIRS = sorted(glob.glob(f"{BASE}/images/*"))   # immutable store, by flight

SAM_GEN_CFG = dict(
    points_per_side=96, pred_iou_thresh=0.60, stability_score_thresh=0.70,
    crop_n_layers=1, crop_n_points_downscale_factor=2,
    min_mask_region_area=25, box_nms_thresh=0.4,
    output_mode="uncompressed_rle",          # raw caching requirement
)
POINTS_PER_BATCH = 128        # 256 OOMs a 40GB A100; 64 if kernel is crowded

SAM_TAG = (f"pps{SAM_GEN_CFG['points_per_side']}"
           f"-L{SAM_GEN_CFG['crop_n_layers']}"
           f"-iou{int(100*SAM_GEN_CFG['pred_iou_thresh'])}"
           f"-st{int(100*SAM_GEN_CFG['stability_score_thresh'])}"
           f"-nms{int(100*SAM_GEN_CFG['box_nms_thresh'])}"
           f"-mra{SAM_GEN_CFG['min_mask_region_area']}")
RAW_DIR = f"{BASE}/raw/{SAM_TAG}"
os.makedirs(RAW_DIR, exist_ok=True)

# all caches live under raw/<tag>/ since the clean_data migration merged
# the legacy December dirs in; the search list stays for future flexibility
RAW_SEARCH = [RAW_DIR]
print(f"raw layer: {SAM_TAG}\n  dir: {RAW_DIR}\n  search: {RAW_SEARCH}")

# %% ===== CELL 2: frame set ==================================================
import glob, os

FRAME_SET = "eval92"
if FRAME_SET == "eval92":
    STEMS = sorted(os.path.splitext(os.path.basename(p))[0] for p in
        glob.glob(f"{BASE}/production_store/eval-v3-2026-09/frames/*.npz"))
    STEMS = [st for st in STEMS if st not in {"P0380046", "P0420640"}]
    assert len(STEMS) == 92, f"eval92: expected 92, got {len(STEMS)}"
elif FRAME_SET == "labeled130":
    # the training corpus, straight from the review register: all turtle
    # frames plus the blind-verified empties (= eval92's empty half)
    import csv
    rows = list(csv.DictReader(open(f"{BASE}/frame_status.csv")))
    STEMS = sorted(r["stem"] for r in rows
                   if r["status"] == "turtle"
                   or (r["status"] == "empty" and r["provenance"] == "blind"))
    STEMS = [st for st in STEMS if st not in {"P0380046", "P0420640"}]
    print(f"labeled130: {len(STEMS)} frames (expect ~130)")
else:
    raise ValueError(f"unknown FRAME_SET {FRAME_SET}")

def find_img(st):
    for d in IMG_DIRS:
        h = glob.glob(f"{d}/{st}*.JPG") + glob.glob(f"{d}/{st}*.jpg")
        if h: return h[0]

def find_raw(st):
    for d in RAW_SEARCH:
        p = f"{d}/{st}_rawmasks.npy"
        if os.path.exists(p): return p

todo = [st for st in STEMS if not find_raw(st)]
print(f"{FRAME_SET}: {len(STEMS)} frames | raw cached: "
      f"{len(STEMS)-len(todo)} | need SAM: {len(todo)}")

# %% ===== CELL 3: SAM environment (SKIP when 'need SAM: 0') =================
import sys, subprocess, urllib.request
import numpy as np

try:
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install",
                    "git+https://github.com/facebookresearch/segment-anything.git"],
                   check=True)
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import torch, cv2

if not os.path.exists(SAM_CKPT):
    print("downloading SAM checkpoint ...")
    urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/segment_anything/"
                               "sam_vit_h_4b8939.pth", SAM_CKPT)

from copy import deepcopy as _dc
import segment_anything.utils.amg as _amg
def _cat_nodeepcopy(self, new_stats):      # deepcopy dominated wall time
    for k, v in new_stats.items():
        if k not in self._stats or self._stats[k] is None:
            self._stats[k] = v if isinstance(v, (torch.Tensor, np.ndarray)) \
                else (list(v) if isinstance(v, list) else _dc(v))
        elif isinstance(v, torch.Tensor):
            self._stats[k] = torch.cat([self._stats[k], v], dim=0)
        elif isinstance(v, np.ndarray):
            self._stats[k] = np.concatenate([self._stats[k], v], axis=0)
        elif isinstance(v, list):
            self._stats[k] = self._stats[k] + list(v)
        else:
            raise TypeError(f"MaskData key {k}: {type(v)}")
_amg.MaskData.cat = _cat_nodeepcopy

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "GPU runtime required for the raw pass"
sam = sam_model_registry["vit_h"](checkpoint=SAM_CKPT).to(device)
mask_generator = SamAutomaticMaskGenerator(
    model=sam, points_per_batch=POINTS_PER_BATCH, **SAM_GEN_CFG)
print(f"SAM ready on {device} | output_mode={mask_generator.output_mode}")

# %% ===== CELL 4: raw pass (resumable; SKIP when 'need SAM: 0') =============
import time
import numpy as np, cv2

MAX_THIS_SESSION = 40
assert getattr(mask_generator, "output_mode", None) == "uncompressed_rle"
todo = [st for st in STEMS if not find_raw(st)]
t0, done = time.time(), 0
for st in todo[:MAX_THIS_SESSION]:
    img = cv2.cvtColor(cv2.imread(find_img(st)), cv2.COLOR_BGR2RGB)
    t1 = time.time()
    masks = mask_generator.generate(img)
    np.save(f"{RAW_DIR}/{st}_rawmasks.npy",
            np.array(masks, dtype=object), allow_pickle=True)
    done += 1
    print(f"[{done}] {st}: {len(masks)} raw masks, {time.time()-t1:.0f}s")
print(f"session done, {len(todo)-done} remain; rerun to continue")

# %% ===== CELL 5: universe config ===========================================
# Independent of CELLS 1-4: change these knobs and rerun 5-7 only.
AREA_MIN, AREA_MAX = 360, 12000     # v3 was 400-12000
DEDUP_PX = 15                       # v3 was 30
SIDE = 160
CENTERING = "bbox_center"
DET_MERGE_PX = 20                   # recorded; APPLIED in N6 post-threshold
SAVE_CROPS = True

UNIV_TAG = f"{SAM_TAG}__{FRAME_SET}_a{AREA_MIN}-{AREA_MAX}_d{DEDUP_PX}_s{SIDE}"
UNIV_DIR = f"{BASE}/universes/{UNIV_TAG}/frames"
MANIFEST = f"{BASE}/universes/{UNIV_TAG}/universe.json"
os.makedirs(UNIV_DIR, exist_ok=True)
print(f"universe: {UNIV_TAG}")

# %% ===== CELL 6: build universe store ======================================
import numpy as np, cv2, time

def crop_side(img, cx, cy):
    H, W = img.shape[:2]
    x0, y0 = int(round(cx)) - SIDE // 2, int(round(cy)) - SIDE // 2
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x0 + SIDE - W), max(0, y0 + SIDE - H)
    c = img[max(0, y0):min(H, y0 + SIDE), max(0, x0):min(W, x0 + SIDE)]
    if pl or pt or pr or pb:
        c = cv2.copyMakeBorder(c, pt, pb, pl, pr, cv2.BORDER_REFLECT)
    return c

missing = [st for st in STEMS if not find_raw(st)]
assert not missing, f"raw cache incomplete: {len(missing)} frames (CELL 4)"

t0, n_tot = time.time(), 0
for k, st in enumerate(STEMS, 1):
    out = f"{UNIV_DIR}/{st}.npz"
    if os.path.exists(out):
        n_tot += len(np.load(out)["mask_id"]); continue
    masks = list(np.load(find_raw(st), allow_pickle=True))
    rec = []                               # (raw index, area, cx, cy, bbox)
    for i, m in enumerate(masks):
        if not (AREA_MIN <= m["area"] <= AREA_MAX):
            continue
        bx, by, bw, bh = m["bbox"]
        rec.append((i, m["area"], bx + bw / 2.0, by + bh / 2.0,
                    (bx, by, bx + bw, by + bh)))
    kept = []                              # larger-first centroid dedup
    for r in sorted(rec, key=lambda r: -r[1]):
        if all((r[2]-k2[2])**2 + (r[3]-k2[3])**2 >= DEDUP_PX**2 for k2 in kept):
            kept.append(r)
    img = cv2.cvtColor(cv2.imread(find_img(st)), cv2.COLOR_BGR2RGB)
    payload = dict(
        mask_id=np.array([r[0] for r in kept], np.int32),
        area=np.array([r[1] for r in kept], np.int32),
        cx=np.array([r[2] for r in kept], np.float32),
        cy=np.array([r[3] for r in kept], np.float32),
        bbox=np.array([r[4] for r in kept], np.int32))
    if SAVE_CROPS:
        payload["crop"] = np.stack([crop_side(img, r[2], r[3]) for r in kept]) \
            if kept else np.zeros((0, SIDE, SIDE, 3), np.uint8)
    np.savez_compressed(out, **payload)
    n_tot += len(kept)
    print(f"[{k}/{len(STEMS)}] {st}: {len(kept)} candidates "
          f"({(time.time()-t0)/60:.0f} min)")
print(f"\nuniverse store complete: {n_tot} candidates on {len(STEMS)} frames "
      f"({n_tot/len(STEMS):.0f}/frame)")

# %% ===== CELL 7: write universe.json =======================================
import json, time, os

if os.path.exists(MANIFEST):
    old = json.load(open(MANIFEST))
    assert not old.get("frozen"), \
        "universe.json is FROZEN - change a knob (new tag) instead"
manifest = dict(
    univ_tag=UNIV_TAG, sam_tag=SAM_TAG, frame_set=FRAME_SET,
    n_frames=len(STEMS),
    sam=dict(SAM_GEN_CFG, checkpoint=os.path.basename(SAM_CKPT)),
    area_min=AREA_MIN, area_max=AREA_MAX, dedup_px=DEDUP_PX,
    dedup_rule="larger-first centroid suppression on bbox centers",
    crop_side=SIDE, centering=CENTERING, edge_ignore="none",
    det_merge_px=DET_MERGE_PX,
    det_merge_note="applied in N6 after thresholding, not here",
    raw_cache_search=RAW_SEARCH,
    raw_note=("eval92 raw masks built 2026-12-15/16; a (400,30) replay of "
              "this cache reproduced the v3 store's GT coverage exactly"),
    frozen=False,                      # N4 flips this when the gen certifies
    written=time.strftime("%Y-%m-%d %H:%M"))
json.dump(manifest, open(MANIFEST, "w"), indent=2)
print(json.dumps(manifest, indent=2))

# register this universe so later notebooks look it up by name
GEN = "r3"
REG = f"{BASE}/instruments/registry.json"
os.makedirs(f"{BASE}/instruments", exist_ok=True)
reg = json.load(open(REG)) if os.path.exists(REG) else {}
reg.setdefault(GEN, {}).setdefault("universes", {})[FRAME_SET] = UNIV_TAG
json.dump(reg, open(REG, "w"), indent=2)
print(f"registered: {GEN} / {FRAME_SET} -> {UNIV_TAG}")
print(f"\nN1 complete for {UNIV_TAG}.")
