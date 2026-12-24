# ============================================================================
# N1.5 - PROPOSAL LAB   (sibling of N1; see PIPELINE.md)
#
# The standing notebook for the question "what is the proposal stage losing,
# and would different settings fix it?" Standardizes the December 2026 audit
# work (funnel, loss taxonomy, knob sweep, A/B diff) and the August SAM
# factorial. Two experiment axes, priced differently:
#
#   POST-PROCESSING axis - free. Replays an existing raw cache.
#   SAM axis            - a GPU purchase, made knowingly. Mints a new raw
#                         cache into the same tag-keyed raw/ layer N1 uses,
#                         so nothing is ever wasted: adopt a winner by
#                         pointing N1 at its tag.
#
# Invariants: NEVER writes universes, the ledger, or the registry. Adoption
# always flows through N1. Outputs go to proposal_lab/ only (plus raw
# caches minted under raw/<tag>/).
#
# Cells: 1 config+helpers | 2 digest a (tag, frame set) | 3 funnel |
#        4 loss taxonomy | 5 knob grid | 6 A-vs-B knob diff |
#        7 SAM axis: mint a candidate raw cache (GPU) |
#        8 cross-cache diff | 9 experiment report
# ============================================================================

# %% ===== CELL 1: config + helpers ==========================================
import os, glob, json, csv, re
import numpy as np

BASE = "/content/drive/MyDrive/salt_marsh/turtles/from_mass"
LAB  = f"{BASE}/proposal_lab"
os.makedirs(LAB, exist_ok=True)
GT_CSV   = f"{BASE}/training_v3/gt_v3_points.csv"
IMG_DIRS = (sorted(glob.glob(f"{BASE}/images/*")) +      # new store first
            [f"{BASE}/labeled-images/raw_images",         # legacy fallback
             f"{BASE}/non_turtles", f"{BASE}/unreviewed"])

# the frozen production SAM config and its tag (what r3 ships with)
FROZEN_SAM = dict(points_per_side=96, pred_iou_thresh=0.60,
                  stability_score_thresh=0.70, crop_n_layers=1,
                  crop_n_points_downscale_factor=2, min_mask_region_area=25,
                  box_nms_thresh=0.4, output_mode="uncompressed_rle")
def sam_tag(cfg):
    return (f"pps{cfg['points_per_side']}-L{cfg['crop_n_layers']}"
            f"-iou{int(100*cfg['pred_iou_thresh'])}"
            f"-st{int(100*cfg['stability_score_thresh'])}"
            f"-nms{int(100*cfg['box_nms_thresh'])}"
            f"-mra{cfg['min_mask_region_area']}")
FROZEN_TAG = sam_tag(FROZEN_SAM)

def raw_search(tag):
    dirs = [f"{BASE}/raw/{tag}"]
    if tag == FROZEN_TAG:               # legacy caches, verified same config
        dirs += [f"{BASE}/training_v3/raw_rle_eval",
                 f"{BASE}/training_v3/audit_raw"]
    return dirs

def find_raw(tag, st):
    for d in raw_search(tag):
        p = f"{d}/{st}_rawmasks.npy"
        if os.path.exists(p): return p

def find_img(st):
    for d in IMG_DIRS:
        h = glob.glob(f"{d}/{st}*.JPG") + glob.glob(f"{d}/{st}*.jpg")
        if h: return h[0]

pcode = lambda n: (re.match(r"(P\d+)", os.path.splitext(os.path.basename(n))[0])
                   or [None, n])[1]
gt = {}
with open(GT_CSV, newline="") as f:
    for r in csv.DictReader(f):
        gt.setdefault(pcode(r["image_name"]), []).append(
            (float(r["x"]), float(r["y"])))

def rle_contains(seg, x, y):
    """uncompressed SAM RLE is column-major, counts start with zeros"""
    h, w = seg["size"]
    xi, yi = int(round(x)), int(round(y))
    if not (0 <= xi < w and 0 <= yi < h): return False
    target = xi * h + yi
    pos, val = 0, 0
    for c in seg["counts"]:
        if pos <= target < pos + c: return val == 1
        pos += c; val ^= 1
    return False

# experiment ledger: SHARED across all labs (proposal, scorer, ...), one
# JSON line per measurement, append-only. Every lab notebook uses this same
# helper with its own lab= name; CELL 9 renders the combined history.
LEDGER = f"{BASE}/experiments.jsonl"
def log(kind, lab="proposal", **data):
    import time as _t
    rec = dict(when=_t.strftime("%Y-%m-%d %H:%M"), lab=lab, kind=kind, **data)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec

# frame sets
def frame_set(name):
    if name == "eval92":
        s = sorted(os.path.splitext(os.path.basename(p))[0] for p in
            glob.glob(f"{BASE}/production_store/eval-v3-2026-09/frames/*.npz"))
        return [st for st in s if st not in {"P0380046", "P0420640"}]
    if name == "loss_panel":
        # frames carrying proposal-stage misses per the latest N5 report,
        # plus seeded healthy controls - the cheap first pass for SAM trials
        fn = sorted(glob.glob(f"{BASE}/instruments/*/posthoc/false_negatives.csv"))
        assert fn, "no N5 false_negatives.csv found - run N5 first"
        loss = set()
        for r in csv.DictReader(open(fn[-1])):
            if r["cause"] in ("NOT_PROPOSED",): loss.add(r["stem"])
        ev = frame_set("eval92")
        ctrl = list(np.random.default_rng(7).choice(
            [s for s in ev if s not in loss and gt.get(s)], 6, replace=False))
        return sorted(loss | set(ctrl))
    raise ValueError(name)

print(f"frozen SAM tag: {FROZEN_TAG}")
print(f"loss_panel: {frame_set('loss_panel')}")

# %% ===== CELL 2: digest a (tag, frame set) =================================
# One pass over the raw cache extracts, per frame: every mask's (area, cx,
# cy, bbox) and, per GT point, which masks contain it. Everything downstream
# is instant CPU over this digest. Cached to disk per (tag, frame set).
import pickle, time

TAG   = FROZEN_TAG          # which raw cache to digest
FSET  = "eval92"            # eval92 | loss_panel

DIGEST = f"{LAB}/digest-{TAG}-{FSET}.pkl"
if os.path.exists(DIGEST):
    D = pickle.load(open(DIGEST, "rb"))
    print(f"digest loaded: {len(D)} frames")
else:
    D, t0 = {}, time.time()
    stems = frame_set(FSET)
    missing = [st for st in stems if not find_raw(TAG, st)]
    assert not missing, (f"{len(missing)} frames lack raw cache under {TAG} "
                         f"(first: {missing[0]}) - mint it in CELL 7")
    for k, st in enumerate(stems, 1):
        masks = list(np.load(find_raw(TAG, st), allow_pickle=True))
        meta = []
        for m in masks:
            bx, by, bw, bh = m["bbox"]
            meta.append((int(m["area"]), bx + bw/2.0, by + bh/2.0,
                         (bx, by, bx + bw, by + bh)))
        cover = {}
        for pi, (x, y) in enumerate(gt.get(st, [])):
            hits = []
            for mi, m in enumerate(masks):
                bx, by, bw, bh = m["bbox"]
                if not (bx <= x <= bx+bw and by <= y <= by+bh): continue
                if rle_contains(m["segmentation"], x, y): hits.append(mi)
            cover[pi] = hits
        D[st] = dict(masks=meta, cover=cover)
        print(f"[{k}/{len(stems)}] {st}: {len(meta)} masks "
              f"({(time.time()-t0)/60:.0f} min)")
    pickle.dump(D, open(DIGEST, "wb"))
    print(f"digest written: {DIGEST}")

def replay(D, amin, amax, dedup):
    """band + larger-first centroid dedup over the digest.
    returns {stem: kept mask indices}"""
    out = {}
    for st, d in D.items():
        rec = [(i, a, cx, cy) for i, (a, cx, cy, bb) in enumerate(d["masks"])
               if amin <= a <= amax]
        kept = []
        for i, a, cx, cy in sorted(rec, key=lambda r: -r[1]):
            if all((cx-k[2])**2 + (cy-k[3])**2 >= dedup**2 for k in kept):
                kept.append((i, a, cx, cy))
        out[st] = {k[0] for k in kept}
    return out

# %% ===== CELL 3: coverage funnel ===========================================
# Three metrics, definitions pinned so they can never wear one name again:
#   RAW      - the point lies inside at least one raw SAM mask
#   KEPT-box - an after-band-and-dedup candidate's BBOX contains the point
#   KEPT-mask- an after-band-and-dedup candidate's MASK contains the point
AMIN, AMAX, DEDUP = 360, 12000, 15      # knobs under study

kept = replay(D, AMIN, AMAX, DEDUP)
n_pts = sum(len(gt.get(st, [])) for st in D)
raw_c, kbox, kmask = 0, 0, 0
for st, d in D.items():
    K = kept[st]
    for pi, (x, y) in enumerate(gt.get(st, [])):
        hits = d["cover"][pi]
        if hits: raw_c += 1
        if any(mi in K for mi in hits): kmask += 1
        if any(mi in K and d["masks"][mi][3][0] <= x <= d["masks"][mi][3][2]
               and d["masks"][mi][3][1] <= y <= d["masks"][mi][3][3]
               for mi in range(len(d["masks"]))
               if mi in K): kbox += 1
print(f"funnel at ({AMIN},{AMAX},{DEDUP}) on {FSET} [{TAG}]:")
print(f"  animals          {n_pts}")
print(f"  RAW mask cover   {raw_c}  ({raw_c/n_pts:.1%})")
print(f"  KEPT-box cover   {kbox}  ({kbox/n_pts:.1%})")
print(f"  KEPT-mask cover  {kmask}  ({kmask/n_pts:.1%})")
log("funnel", tag=TAG, fset=FSET, amin=AMIN, amax=AMAX, dedup=DEDUP,
    animals=n_pts, raw=raw_c, kept_box=kbox, kept_mask=kmask)

# %% ===== CELL 4: loss taxonomy =============================================
# For every point without KEPT-mask cover, the stage that killed it.
from collections import Counter
tax, rows = Counter(), []
for st, d in D.items():
    K = kept[st]
    for pi, (x, y) in enumerate(gt.get(st, [])):
        hits = d["cover"][pi]
        if any(mi in K for mi in hits):
            tax["HAS_OWN_KEPT"] += 1; continue
        if not hits:
            cause = "NEVER_PROPOSED"
        else:
            areas = [d["masks"][mi][0] for mi in hits]
            inband = [mi for mi in hits if AMIN <= d["masks"][mi][0] <= AMAX]
            if inband:
                cause = "DEDUP_KILLED"
            elif min(areas) > AMAX:
                cause = "BAND_HIGH"
            else:
                cause = "BAND_LOW"
        tax[cause] += 1
        best = max(hits, key=lambda mi: -abs(d["masks"][mi][0] - 2000)) \
               if hits else None
        rows.append((st, pi, x, y, cause,
                     d["masks"][best][0] if best is not None else ""))
print(f"loss taxonomy at ({AMIN},{AMAX},{DEDUP}):")
for c, n in tax.most_common(): print(f"  {c:15s} {n}")
with open(f"{LAB}/taxonomy-{TAG}-{FSET}-a{AMIN}d{DEDUP}.csv", "w",
          newline="") as f:
    w = csv.writer(f)
    w.writerow(["stem", "pt", "x", "y", "cause", "best_mask_area"])
    w.writerows(rows)
log("taxonomy", tag=TAG, fset=FSET, amin=AMIN, amax=AMAX, dedup=DEDUP,
    **{c: n for c, n in tax.items()})

# %% ===== CELL 5: knob grid =================================================
GRID_AMIN  = [300, 330, 360, 400]
GRID_DEDUP = [10, 15, 20, 30]
BASELINES  = [(400, 30), (360, 15)]     # pinned: deployed v3, frozen r3

print(f"{'amin':>5} {'dedup':>6} {'kept-mask':>10} {'kept-box':>9} "
      f"{'cands/frame':>12}")
for amin in GRID_AMIN:
    for dd in GRID_DEDUP:
        kk = replay(D, amin, AMAX, dd)
        km, kb, nc = 0, 0, 0
        for st, d in D.items():
            K = kk[st]; nc += len(K)
            for pi, (x, y) in enumerate(gt.get(st, [])):
                hits = d["cover"][pi]
                if any(mi in K for mi in hits): km += 1
                if any(mi in K and d["masks"][mi][3][0] <= x <= d["masks"][mi][3][2]
                       and d["masks"][mi][3][1] <= y <= d["masks"][mi][3][3]
                       for mi in K): kb += 1
        mark = "  <-- " + "/".join(f"{a},{b}" for a, b in BASELINES
                                   if (a, b) == (amin, dd)) \
               if (amin, dd) in BASELINES else ""
        print(f"{amin:5d} {dd:6d} {km:10d} {kb:9d} {nc/len(D):12.0f}{mark}")
        log("grid_row", tag=TAG, fset=FSET, amin=amin, amax=AMAX, dedup=dd,
            kept_mask=km, kept_box=kb, cands_per_frame=round(nc/len(D)))

# %% ===== CELL 6: A-vs-B knob diff ==========================================
A = (400, 30)                     # (amin, dedup)
B = (360, 15)
kA, kB = replay(D, A[0], AMAX, A[1]), replay(D, B[0], AMAX, B[1])
def covered(kk, d, pi): return any(mi in kk for mi in d["cover"][pi])
gain, loss = [], []
for st, d in D.items():
    for pi, (x, y) in enumerate(gt.get(st, [])):
        a, b = covered(kA[st], d, pi), covered(kB[st], d, pi)
        if b and not a: gain.append((st, pi, x, y))
        if a and not b: loss.append((st, pi, x, y))
print(f"{A} -> {B}: +{len(gain)} gained, -{len(loss)} LOST")
for st, pi, x, y in loss: print(f"  LOST  {st} pt{pi} ({x:.0f},{y:.0f})")
for st, pi, x, y in gain: print(f"  gain  {st} pt{pi} ({x:.0f},{y:.0f})")
log("ab_knobs", tag=TAG, fset=FSET, A=list(A), B=list(B),
    gained=len(gain), lost=len(loss),
    lost_points=[f"{st}:{pi}" for st, pi, x, y in loss])

# %% ===== CELL 7: SAM axis - mint a candidate raw cache (GPU) ===============
# A candidate config is a real purchase: it generates into raw/<its tag>,
# permanent and adoptable. Run on loss_panel first; full set for finalists.
CAND_SAM = dict(FROZEN_SAM)          # edit the knob(s) under study, e.g.:
# CAND_SAM["points_per_side"] = 128
CAND_TAG = sam_tag(CAND_SAM)
CAND_FSET = "loss_panel"
assert CAND_TAG != FROZEN_TAG, "candidate equals the frozen config - edit it"
RAW_OUT = f"{BASE}/raw/{CAND_TAG}"
os.makedirs(RAW_OUT, exist_ok=True)
print(f"candidate: {CAND_TAG} on {CAND_FSET}")

import torch, cv2, sys, subprocess, urllib.request, time
try:
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install",
        "git+https://github.com/facebookresearch/segment-anything.git"],
        check=True)
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from copy import deepcopy as _dc
import segment_anything.utils.amg as _amg
def _cat(self, new):
    for k, v in new.items():
        if k not in self._stats or self._stats[k] is None:
            self._stats[k] = v if isinstance(v, (torch.Tensor, np.ndarray)) \
                else (list(v) if isinstance(v, list) else _dc(v))
        elif isinstance(v, torch.Tensor):
            self._stats[k] = torch.cat([self._stats[k], v], dim=0)
        elif isinstance(v, np.ndarray):
            self._stats[k] = np.concatenate([self._stats[k], v], axis=0)
        else: self._stats[k] = self._stats[k] + list(v)
_amg.MaskData.cat = _cat
assert torch.cuda.is_available(), "GPU required for the SAM axis"
SAM_CKPT = f"{BASE}/sam_vit_h_4b8939.pth"
if not os.path.exists(SAM_CKPT):
    urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/"
        "segment_anything/sam_vit_h_4b8939.pth", SAM_CKPT)
sam = sam_model_registry["vit_h"](checkpoint=SAM_CKPT).to("cuda")
gen = SamAutomaticMaskGenerator(model=sam, points_per_batch=64, **CAND_SAM)

for k, st in enumerate(frame_set(CAND_FSET), 1):
    out = f"{RAW_OUT}/{st}_rawmasks.npy"
    if os.path.exists(out): continue
    img = cv2.cvtColor(cv2.imread(find_img(st)), cv2.COLOR_BGR2RGB)
    t0 = time.time()
    masks = gen.generate(img)
    np.save(out, np.array(masks, dtype=object), allow_pickle=True)
    print(f"[{k}] {st}: {len(masks)} masks, {time.time()-t0:.0f}s")
print("candidate raw cache complete - digest it in CELL 2 "
      f"(TAG='{CAND_TAG}', FSET='{CAND_FSET}')")

# %% ===== CELL 8: cross-cache diff ==========================================
# Two raw tags, same frame set and knobs: who covers what. Requires both
# digests on disk (run CELL 2 once per tag).
import pickle
TAG_A, TAG_B = FROZEN_TAG, "EDIT-ME"      # e.g. the CELL 7 candidate tag
DF = "loss_panel"
KN = (360, 12000, 15)
DA = pickle.load(open(f"{LAB}/digest-{TAG_A}-{DF}.pkl", "rb"))
DB = pickle.load(open(f"{LAB}/digest-{TAG_B}-{DF}.pkl", "rb"))
kA2, kB2 = replay(DA, KN[0], KN[1], KN[2]), replay(DB, KN[0], KN[1], KN[2])
print(f"{TAG_A}  vs  {TAG_B}   knobs {KN} on {DF}")
ga, lo = 0, 0
for st in DA:
    if st not in DB: continue
    for pi in DA[st]["cover"]:
        a = any(mi in kA2[st] for mi in DA[st]["cover"][pi])
        b = any(mi in kB2[st] for mi in DB[st]["cover"][pi])
        if b and not a: ga += 1; print(f"  gain  {st} pt{pi}")
        if a and not b: lo += 1; print(f"  LOST  {st} pt{pi}")
print(f"B gains {ga}, B loses {lo}; candidate load "
      f"{np.mean([len(kB2[s]) for s in kB2]):.0f}/frame vs "
      f"{np.mean([len(kA2[s]) for s in kA2]):.0f}")
log("ab_cache", tag_a=TAG_A, tag_b=TAG_B, fset=DF, knobs=list(KN),
    b_gains=ga, b_loses=lo,
    load_a=round(float(np.mean([len(kA2[s]) for s in kA2]))),
    load_b=round(float(np.mean([len(kB2[s]) for s in kB2]))))

# %% ===== CELL 9: experiment history ========================================
# Renders the append-only ledger (proposal_lab/experiments.jsonl) that
# every cell above logs into. Run any time to see what has been tried.
import json, os
assert os.path.exists(LEDGER), "no experiments logged yet"
recs = [json.loads(l) for l in open(LEDGER) if l.strip()]
print(f"{len(recs)} entries in {LEDGER}\n")
by_kind = {}
for r in recs:
    by_kind.setdefault((r.get("lab", "?"), r["kind"]), []).append(r)

known = [("proposal", k) for k in
         ["funnel", "grid_row", "ab_knobs", "ab_cache", "taxonomy"]]
others = [k for k in by_kind if k not in known]
for lab, kind in known + sorted(others):
    rows = by_kind.get((lab, kind), [])
    if not rows: continue
    print(f"--- [{lab}] {kind} ({len(rows)}) ---")
    if kind == "grid_row":
        # dedupe grid rows: newest result per (tag,fset,amin,dedup)
        seen = {}
        for r in rows: seen[(r["tag"], r["fset"], r["amin"], r["dedup"])] = r
        for k2 in sorted(seen):
            r = seen[k2]
            print(f"  {r['when']}  {r['tag'][:14]}.. {r['fset']:<10} "
                  f"a{r['amin']:<4}d{r['dedup']:<3} "
                  f"mask {r['kept_mask']:<4} box {r['kept_box']:<4} "
                  f"{r['cands_per_frame']}/frame")
    else:
        for r in rows[-12:]:
            body = {k: v for k, v in r.items() if k not in ("when", "kind")}
            print(f"  {r['when']}  " + json.dumps(body)[:150])
    print()
