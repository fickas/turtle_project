# ============================================================================
# N6 - APPLY + CERTIFY   (pipeline notebook 6 of 6; see PIPELINE.md)
#
# Reads ONLY the registry (and what it points to). Two jobs:
#
#   CERTIFY (cells 1-3): run the exact frozen artifact - final bundles,
#   sha-checked, frozen refs, frozen T - over the eval92 frames of the
#   frozen universe, and print the certification table next to the OOF
#   estimate and the previous generation. These numbers are IN-SAMPLE
#   (deployment certification + regression check), never "performance".
#
#   APPLY (cells 4-6): score NEW frames (a survey folder) end-to-end -
#   SAM at the frozen settings, band/dedup from the frozen universe spec,
#   final scorers, frozen T - writing per-frame npz + boxes.json for the
#   review app. This is the production notebook for generation r3.
#
# Cells: 1 config+sha | 2 load instruments (GPU) | 3 certification exam |
#        4 apply config + SAM env | 5 apply loop | 6 apply manifest
# ============================================================================

# %% ===== CELL 1: config + sha checks =======================================
import os, glob, json, hashlib

BASE = "/content/drive/MyDrive/salt_marsh/turtles/clean_data"
GEN  = "r3"
TRAIN_FRAME_SET = "labeled130"

reg = json.load(open(f"{BASE}/instruments/registry.json"))[GEN]
assert reg.get("frozen"), f"{GEN} is not frozen - nothing to certify"
T_ENS    = reg["T_ENS"]
UNIV_TAG = reg["universes"][TRAIN_FRAME_SET]
UNIV_DIR = f"{BASE}/universes/{UNIV_TAG}"
UMAN     = json.load(open(f"{UNIV_DIR}/universe.json"))
PROBE_RUN = f"{BASE}/runs/{reg['probe_run']}"
CNN_RUN   = f"{BASE}/runs/{reg['cnn_run']}"
REFS_NPZ  = f"{BASE}/{reg['refs']}"
GT_CSV    = f"{BASE}/ledger/gt_points.csv"
IMG_DIRS = sorted(glob.glob(f"{BASE}/images/*"))   # immutable store, by flight

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
assert sha(f"{PROBE_RUN}/probe.joblib") == reg["probe_sha256"], "probe sha!"
assert sha(f"{CNN_RUN}/cnn.pt") == reg["cnn_sha256"], "cnn sha!"
print(f"{GEN}: bundles verified | T_ENS={T_ENS} | universe {UNIV_TAG}")

# %% ===== CELL 2: load the frozen instruments (GPU) =========================
import numpy as np, torch, torch.nn as nn, joblib, yaml
from transformers import CLIPModel, CLIPProcessor
from torchvision.models import inception_v3, Inception_V3_Weights
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "GPU runtime required"

pcfg = yaml.safe_load(open(f"{PROBE_RUN}/config.resolved.yaml"))
CLIP_ID = pcfg["clip"]["model_id"]; EMB_DIM = pcfg["clip"]["embedding_dim"]
clip_model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
clip_processor = CLIPProcessor.from_pretrained(CLIP_ID)
_shim = lambda o: o.pooler_output if hasattr(o, "pooler_output") else o
probe = joblib.load(f"{PROBE_RUN}/probe.joblib")

ccfg = yaml.safe_load(open(f"{CNN_RUN}/config.resolved.yaml"))["cnn"]
CNN_IN = ccfg["input_px"]
cnn = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
cnn.aux_logits = False; cnn.AuxLogits = None
cnn.fc = nn.Linear(2048, 1)
cnn.load_state_dict(torch.load(f"{CNN_RUN}/cnn.pt", map_location=device))
cnn = cnn.to(device).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

zr = np.load(REFS_NPZ, allow_pickle=True)
PROBE_REF = np.sort(zr["probe_ref"]); INC_REF = np.sort(zr["inception_ref"])
def quant(ref, x): return np.searchsorted(ref, x, side="right") / len(ref)

@torch.no_grad()
def probe_scores(crops, batch=64):
    out = np.zeros(len(crops), np.float32)
    for i in range(0, len(crops), batch):
        ims = [Image.fromarray(c) for c in crops[i:i+batch]]
        inp = clip_processor(images=ims, return_tensors="pt").to(device)
        f = torch.nn.functional.normalize(
            _shim(clip_model.get_image_features(**inp)), dim=-1).cpu().numpy()
        out[i:i+len(ims)] = probe.predict_proba(f)[:, 1]
    return out

@torch.no_grad()
def cnn_scores(crops, batch=64):
    out = np.zeros(len(crops), np.float32)
    for i in range(0, len(crops), batch):
        x = torch.from_numpy(np.ascontiguousarray(
            np.stack(crops[i:i+batch]))).permute(0, 3, 1, 2).float().div_(255)
        x = torch.nn.functional.interpolate(
            x, size=CNN_IN, mode="bicubic", align_corners=False).clamp_(0, 1)
        x = x.sub_(MEAN).div_(STD).to(device)
        out[i:i+len(x)] = torch.sigmoid(cnn(x).squeeze(1)).cpu().numpy()
    return out

def ens(crops):
    return 0.5 * (quant(PROBE_REF, probe_scores(crops)) +
                  quant(INC_REF, cnn_scores(crops)))
print("frozen instruments loaded")

# %% ===== CELL 3: certification exam on eval92 ==============================
# Final models over the frozen universe's eval frames. Scores cached per
# frame, so a rerun is free.
import numpy as np, csv, re, glob, os, time

CERT_DIR = f"{BASE}/instruments/{GEN}/certification"
os.makedirs(CERT_DIR, exist_ok=True)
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

S = {}
for k, st in enumerate(eval92, 1):
    cpath = f"{CERT_DIR}/{st}_scores.npz"
    if os.path.exists(cpath):
        S[st] = np.load(cpath)["s"]; continue
    z = np.load(f"{UNIV_DIR}/frames/{st}.npz")
    s = ens(list(z["crop"])) if len(z["mask_id"]) else np.zeros(0, np.float32)
    np.savez_compressed(cpath, s=s.astype(np.float32))
    S[st] = s
    if k % 10 == 0: print(f"[{k}/{len(eval92)}] scored through {st}")

n_animals = sum(len(gt.get(st, [])) for st in eval92)
empties = [st for st in eval92 if not gt.get(st)]
def exam(T):
    det, tp, fp_t, fp_e, clean = 0, 0, 0, 0, 0
    for st in eval92:
        z = np.load(f"{UNIV_DIR}/frames/{st}.npz")
        B, pts, s = z["bbox"], gt.get(st, []), S[st]
        hit_pts, n_fp = set(), 0
        for j in range(len(B)):
            if s[j] < T: continue
            x0, y0, x1, y1 = B[j]
            owned = [i for i, (x, yy) in enumerate(pts)
                     if x0 <= x <= x1 and y0 <= yy <= y1]
            if owned: tp += 1; hit_pts.update(owned)
            else: n_fp += 1
        det += len(hit_pts)
        if pts: fp_t += n_fp
        else:
            fp_e += n_fp; clean += (n_fp == 0)
    return det, tp, fp_t, fp_e, tp / max(1, tp + fp_t + fp_e), clean

print(f"\nCERTIFICATION (in-sample, final models, frozen T={T_ENS}):")
d, tp, ft, fe, p, c = exam(T_ENS)
print(f"  recall {d/n_animals:.3f} ({d}/{n_animals})  FP {ft}/{fe}  "
      f"precision {p:.3f}  clean {c}/{len(empties)}")
print(f"\n  OOF estimate at same T (N4):  recall 0.706 (115)  FP 9/2  "
      f"precision 0.914  clean 40/42")
print(f"  v3 in-sample exam (deployed): recall 0.761 (124)  FP 4/4  "
      f"precision 0.935  clean 38/42")
print("  certification - OOF gap = measured in-sample optimism; "
      "report OOF as performance, this table as deployment check")

cert = dict(T_ENS=T_ENS, recall=round(d/n_animals, 4), detected=int(d),
            animals=int(n_animals), tp_boxes=int(tp), fp_turtle=int(ft),
            fp_empty=int(fe), precision=round(p, 4),
            clean_empties=f"{c}/{len(empties)}",
            note="in-sample certification of the frozen artifact",
            run=time.strftime("%Y-%m-%d %H:%M"))
json.dump(cert, open(f"{CERT_DIR}/certification.json", "w"), indent=2)
rp = f"{BASE}/instruments/registry.json"
full = json.load(open(rp)); full[GEN]["certification"] = cert
json.dump(full, open(rp, "w"), indent=2)
print(f"\ncertification written to registry and {CERT_DIR}/certification.json")

# %% ===== CELL 4: APPLY - config + SAM environment ==========================
# Score a flight that tools/ingest_flight.py has installed: set FLIGHT
# to its folder name under images/. Proposal settings come from the
# frozen universe spec - nothing is set by hand here.
import sys, subprocess, urllib.request, time
import numpy as np

FLIGHT    = "survey2-2027xxxx"                # <- an ingested flight
APPLY_DIR = f"{BASE}/images/{FLIGHT}"
assert os.path.isdir(APPLY_DIR), \
    f"flight not installed: run tools/ingest_flight for '{FLIGHT}' first"
RUN_TAG   = f"{GEN}-{FLIGHT}"
APPLY_OUT = f"{BASE}/production_store/{RUN_TAG}/frames"
os.makedirs(APPLY_OUT, exist_ok=True)

AREA_MIN, AREA_MAX = UMAN["area_min"], UMAN["area_max"]
DEDUP_PX, SIDE = UMAN["dedup_px"], UMAN["crop_side"]
SAM_CFG = {k: v for k, v in UMAN["sam"].items() if k != "checkpoint"}
SAM_CKPT = f"{BASE}/sam_vit_h_4b8939.pth"
POINTS_PER_BATCH = 64            # sharing the kernel with CLIP + Inception

try:
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install",
                    "git+https://github.com/facebookresearch/segment-anything.git"],
                   check=True)
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import cv2
from copy import deepcopy as _dc
import segment_anything.utils.amg as _amg
def _cat_nodeepcopy(self, new_stats):
    for k, v in new_stats.items():
        if k not in self._stats or self._stats[k] is None:
            self._stats[k] = v if isinstance(v, (torch.Tensor, np.ndarray)) \
                else (list(v) if isinstance(v, list) else _dc(v))
        elif isinstance(v, torch.Tensor):
            self._stats[k] = torch.cat([self._stats[k], v], dim=0)
        elif isinstance(v, np.ndarray):
            self._stats[k] = np.concatenate([self._stats[k], v], axis=0)
        else:
            self._stats[k] = self._stats[k] + list(v)
_amg.MaskData.cat = _cat_nodeepcopy

if not os.path.exists(SAM_CKPT):
    urllib.request.urlretrieve("https://dl.fbaipublicfiles.com/segment_anything/"
                               "sam_vit_h_4b8939.pth", SAM_CKPT)
sam = sam_model_registry["vit_h"](checkpoint=SAM_CKPT).to(device)
mask_generator = SamAutomaticMaskGenerator(
    model=sam, points_per_batch=POINTS_PER_BATCH, **SAM_CFG)
frames = sorted(glob.glob(f"{APPLY_DIR}/*.JPG") + glob.glob(f"{APPLY_DIR}/*.jpg"))
done = {os.path.basename(p).replace("_scores.npz", "")
        for p in glob.glob(f"{APPLY_OUT}/*_scores.npz")}
print(f"apply: {len(frames)} frames in {APPLY_DIR}, {len(done)} already scored")

# %% ===== CELL 4.5: empty-frame FP audit (sampled, OUT-OF-SAMPLE) ==========
# Random sample of the verified-empty production frames - never seen by
# this generation's models in any form - through the complete frozen
# pipeline. Self-contained: needs only CELLS 1, 2 and 4 run first.
import numpy as np, glob, os, cv2, csv, re, time

N_SAMPLE, SEED = 50, 20261221
AUDIT_DIR = f"{BASE}/instruments/{GEN}/empty_audit"
os.makedirs(AUDIT_DIR, exist_ok=True)

_pc = lambda n: (re.match(r"(P\d+)", os.path.splitext(os.path.basename(n))[0])
                 or [None, n])[1]
_gt_stems = set()
with open(GT_CSV, newline="") as f:
    for r in csv.DictReader(f):
        _gt_stems.add(_pc(r["image_name"]))
_eval = {os.path.splitext(os.path.basename(p))[0] for p in
         glob.glob(f"{BASE}/production_store/eval-v3-2026-09/frames/*.npz")}

def _img(st):
    for d in IMG_DIRS:
        h = glob.glob(f"{d}/{st}*.JPG") + glob.glob(f"{d}/{st}*.jpg")
        if h: return h[0]
    return ""

def _crop(img, cx, cy):
    H, W = img.shape[:2]
    x0, y0 = int(round(cx)) - SIDE // 2, int(round(cy)) - SIDE // 2
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x0 + SIDE - W), max(0, y0 + SIDE - H)
    c = img[max(0, y0):min(H, y0 + SIDE), max(0, x0):min(W, x0 + SIDE)]
    if pl or pt or pr or pb:
        c = cv2.copyMakeBorder(c, pt, pb, pl, pr, cv2.BORDER_REFLECT)
    return c

prod_dirs = [d for d in glob.glob(f"{BASE}/production_store/*/frames")
             if "eval-v3" not in d]
assert prod_dirs, "no production store found under production_store/"
prod_stems = sorted({os.path.basename(p).split("_")[0].replace(".npz", "")
                     for d in prod_dirs for p in glob.glob(f"{d}/*.npz")})
empties_prod = [st for st in prod_stems
                if st not in _gt_stems and st not in _eval and _img(st)]
print(f"verified-empty production frames found: {len(empties_prod)}")

rng = np.random.default_rng(SEED)
sample = sorted(rng.choice(empties_prod,
                size=min(N_SAMPLE, len(empties_prod)), replace=False))
results = {}
for k, st in enumerate(sample, 1):
    cpath = f"{AUDIT_DIR}/{st}_audit.npz"
    if os.path.exists(cpath):
        results[st] = np.load(cpath)["s"]; continue
    img = cv2.cvtColor(cv2.imread(_img(st)), cv2.COLOR_BGR2RGB)
    t0 = time.time()
    masks = mask_generator.generate(img)
    rec = []
    for m in masks:
        if not (AREA_MIN <= m["area"] <= AREA_MAX): continue
        bx, by, bw, bh = m["bbox"]
        rec.append((m["area"], bx + bw/2.0, by + bh/2.0,
                    (bx, by, bx + bw, by + bh)))
    kept = []
    for r in sorted(rec, key=lambda r: -r[0]):
        if all((r[1]-q[1])**2 + (r[2]-q[2])**2 >= DEDUP_PX**2 for q in kept):
            kept.append(r)
    s = ens([_crop(img, r[1], r[2]) for r in kept]) if kept \
        else np.zeros(0, np.float32)
    np.savez_compressed(cpath, s=s.astype(np.float32),
        cx=np.array([r[1] for r in kept], np.float32),
        cy=np.array([r[2] for r in kept], np.float32),
        bbox=np.array([r[3] for r in kept], np.int32).reshape(-1, 4))
    results[st] = s
    print(f"[{k}/{len(sample)}] {st}: {len(kept)} cands, "
          f"{int((s >= T_ENS).sum())} FPs, {time.time()-t0:.0f}s")

fps = {st: int((s >= T_ENS).sum()) for st, s in results.items()}
n_clean = sum(1 for v in fps.values() if v == 0)
print(f"\nEMPTY-FRAME AUDIT (out-of-sample, frozen T={T_ENS}):")
print(f"  clean {n_clean}/{len(fps)} ({n_clean/max(1,len(fps)):.1%})  "
      f"total FPs {sum(fps.values())}  worst frame "
      f"{max(fps.values()) if fps else 0}")
print(f"  eval92 empties (in-corpus): 41/42 clean (97.6%)")
for st, v in sorted(fps.items(), key=lambda t: -t[1]):
    if v: print(f"    {st}: {v} above T")

# %% ===== CELL 4.6: export FP frames for adjudication =======================
# September verified these frames empty against MODEL 2's candidates; a
# model-3 FP is a box no human has judged. Same app loop as N5.
import json, shutil

assert "sample" in dir(), "run CELL 4.5 first (this session)"
_missing = [st for st in sample
            if not os.path.exists(f"{AUDIT_DIR}/{st}_audit.npz")]
assert not _missing, (f"audit incomplete: {len(_missing)} of {len(sample)} "
                      f"frames unscored (first: {_missing[0]}) - rerun CELL 4.5")
assert len(fps) == len(sample), "fps is partial - rerun CELL 4.5 to reload"
fp_frames = [st for st, v in fps.items() if v > 0]
if not fp_frames:
    print("no FP frames in the sample - nothing to adjudicate")
else:
    REV = f"{AUDIT_DIR}/review_frames"; RIMG = f"{AUDIT_DIR}/review_images"
    os.makedirs(REV, exist_ok=True); os.makedirs(RIMG, exist_ok=True)
    for st in fp_frames:
        z = np.load(f"{AUDIT_DIR}/{st}_audit.npz")
        json.dump(dict(image_name=f"{st}.JPG", image_path=_img(st),
                       writer=f"empty-audit-{GEN}", t_ens=T_ENS,
                       boxes=[dict(mask_id=int(i),
                                   bbox=[int(v) for v in z["bbox"][i]],
                                   score=round(float(z["s"][i]), 4),
                                   hit=bool(z["s"][i] >= T_ENS), label=None)
                              for i in range(len(z["s"]))]),
                  open(f"{REV}/{st}_boxes.json", "w"), indent=1)
        src = _img(st)
        dst = f"{RIMG}/{os.path.basename(src)}"
        if not os.path.exists(dst): shutil.copy2(src, dst)
    print(f"{len(fp_frames)} frames exported.")
    print(f"app step 1 -> {RIMG}\napp step 2 -> {REV}")
    print(f"resolve each frame, Export verdicts (and points if any turtle) "
          f"into {AUDIT_DIR}/ , then run the next cell")

# %% ===== CELL 4.7: verdicts back -> corrected audit ========================
import csv, os

assert "fp_frames" in dir(), "run CELLS 4.5 and 4.6 first (this session)"
assert len(fps) == len(sample) and not [
    st for st in sample
    if not os.path.exists(f"{AUDIT_DIR}/{st}_audit.npz")], \
    "audit incomplete - rerun CELL 4.5 before reading verdicts"
if not fp_frames:
    print(f"audit final: clean {n_clean}/{len(fps)} - no adjudication needed")
else:
    VCSV = f"{AUDIT_DIR}/verdicts_review.csv"
    assert os.path.exists(VCSV), f"export verdicts into {AUDIT_DIR} first"
    verd = {}
    for r in csv.DictReader(open(VCSV)):
        if r["mask_id"] == "": continue
        verd[(_pc(r["image_name"]), int(r["mask_id"]))] = r["verdict"]
    n_true_fp, n_turtle, n_open = 0, 0, 0
    for st in fp_frames:
        z = np.load(f"{AUDIT_DIR}/{st}_audit.npz")
        for i in range(len(z["s"])):
            if z["s"][i] < T_ENS: continue
            v = verd.get((st, i), "missing")
            if v == "confirmed": n_turtle += 1
            elif v == "dismissed": n_true_fp += 1
            else: n_open += 1
    assert n_open == 0, f"{n_open} flagged boxes unresolved - finish review"
    clean_corr = sum(1 for st, v in fps.items()
                     if v == 0 or all(
                        verd.get((st, i), "") == "confirmed"
                        for i in range(len(np.load(
                            f"{AUDIT_DIR}/{st}_audit.npz")["s"]))
                        if np.load(f"{AUDIT_DIR}/{st}_audit.npz")["s"][i] >= T_ENS))
    print(f"adjudicated: {n_true_fp} true FPs, {n_turtle} turtles found "
          f"on 'empty' frames")
    print(f"audit final: clean {clean_corr}/{len(fps)} "
          f"({clean_corr/len(fps):.1%}) out-of-sample")
    if n_turtle:
        print("NOTE: confirmed turtles mean those frames were never empty - "
              "add their points to the ledger (assisted provenance) via the "
              "app's points export, and they leave the empty set for all "
              "future audits")
import cv2, numpy as np, json, time

def crop_side_img(img, cx, cy):
    H, W = img.shape[:2]
    x0, y0 = int(round(cx)) - SIDE // 2, int(round(cy)) - SIDE // 2
    pl, pt = max(0, -x0), max(0, -y0)
    pr, pb = max(0, x0 + SIDE - W), max(0, y0 + SIDE - H)
    c = img[max(0, y0):min(H, y0 + SIDE), max(0, x0):min(W, x0 + SIDE)]
    if pl or pt or pr or pb:
        c = cv2.copyMakeBorder(c, pt, pb, pl, pr, cv2.BORDER_REFLECT)
    return c

MAX_THIS_SESSION = 100
n_done = 0
for p in frames:
    st = os.path.splitext(os.path.basename(p))[0]
    if st in done: continue
    if n_done >= MAX_THIS_SESSION: break
    t0 = time.time()
    img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
    masks = mask_generator.generate(img)
    rec = []
    for m in masks:
        if not (AREA_MIN <= m["area"] <= AREA_MAX): continue
        bx, by, bw, bh = m["bbox"]
        rec.append((m["area"], bx + bw/2.0, by + bh/2.0,
                    (bx, by, bx + bw, by + bh)))
    kept = []
    for r in sorted(rec, key=lambda r: -r[0]):
        if all((r[1]-k[1])**2 + (r[2]-k[2])**2 >= DEDUP_PX**2 for k in kept):
            kept.append(r)
    crops = [crop_side_img(img, r[1], r[2]) for r in kept]
    s = ens(crops) if crops else np.zeros(0, np.float32)
    np.savez_compressed(f"{APPLY_OUT}/{st}_scores.npz",
        s=s.astype(np.float32),
        bbox=np.array([r[3] for r in kept], np.int32),
        cx=np.array([r[1] for r in kept], np.float32),
        cy=np.array([r[2] for r in kept], np.float32),
        area=np.array([r[0] for r in kept], np.int32))
    json.dump(dict(image_name=f"{st}.JPG", image_path=p,
                   writer=f"apply-{RUN_TAG}", t_ens=T_ENS,
                   boxes=[dict(mask_id=i, bbox=[int(v) for v in r[3]],
                               score=round(float(s[i]), 4),
                               hit=bool(s[i] >= T_ENS), label=None)
                          for i, r in enumerate(kept)]),
              open(f"{APPLY_OUT}/{st}_boxes.json", "w"), indent=1)
    n_done += 1
    print(f"[{n_done}] {st}: {len(kept)} candidates, "
          f"{int((s >= T_ENS).sum())} hits, {time.time()-t0:.0f}s")
print(f"session done; rerun this cell to continue if frames remain")

# %% ===== CELL 6: APPLY - run manifest ======================================
import json, glob, time
hits_total, frames_scored = 0, 0
for p in sorted(glob.glob(f"{APPLY_OUT}/*_scores.npz")):
    s = np.load(p)["s"]; hits_total += int((s >= T_ENS).sum()); frames_scored += 1
manifest = dict(run=RUN_TAG, gen=GEN, T_ENS=T_ENS, universe_spec=UNIV_TAG,
                probe_run=reg["probe_run"], cnn_run=reg["cnn_run"],
                frames_scored=frames_scored, hits_at_T=hits_total,
                note=("count = verified detections at frozen T after human "
                      "review; review every frame in the app"),
                written=time.strftime("%Y-%m-%d %H:%M"))
json.dump(manifest, open(f"{BASE}/production_store/{RUN_TAG}/run_manifest.json",
                         "w"), indent=2)
print(json.dumps(manifest, indent=2))
print(f"\nreview in the app: images -> {APPLY_DIR}, detections -> {APPLY_OUT}")
