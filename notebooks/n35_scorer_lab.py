# ============================================================================
# N3.5 - SCORER LAB   (sibling of N3; see PIPELINE.md and N1.5)
#
# Experiments on the CNN (and the ensemble combiner) aimed at the DRAG
# family: animals the probe scores ~0.99 while the CNN scores ~0. One
# notebook; each experiment is a RECIPE DELTA pushed through fixed
# machinery, so results are comparable across weeks.
#
# Discipline (non-negotiable):
#   - every experiment scores by grouped 5-fold OOF, same folds as N3
#   - fixed epochs, no best-epoch selection
#   - identical manifest and negative sampling across experiments
#   - metrics logged to the SHARED ledger (experiments.jsonl, lab="scorer")
#   - experiment artifacts live under scorer_lab/x-<name>/, never under
#     runs/ - they cannot impersonate release bundles
#
# Cells: 1 config | 2 data: manifest, crops, flags, drag panel |
#        3 model + training machinery | 4 train_and_measure(delta) |
#        5 EXP 0: ensemble weight sweep (free, no training) |
#        6-10 EXP 1-5: weighting / focal / photometric aug / unfreeze / crop
# ============================================================================

# %% ===== CELL 1: config =====================================================
import os, glob, json, csv, re, time
import numpy as np

BASE = "/content/drive/MyDrive/salt_marsh/turtles/from_mass"
GEN  = "r3"
LABD = f"{BASE}/scorer_lab"
os.makedirs(LABD, exist_ok=True)

reg = json.load(open(f"{BASE}/instruments/registry.json"))[GEN]
T_ENS    = reg["T_ENS"]
UNIV_TAG = reg["universes"]["labeled130"]
UNIV_DIR = f"{BASE}/universes/{UNIV_TAG}"
PROBE_RUN = f"{BASE}/runs/{reg['probe_run']}"
CNN_RUN   = f"{BASE}/runs/{reg['cnn_run']}"
GT_CSV   = f"{BASE}/training_v3/gt_v3_points.csv"

LEDGER = f"{BASE}/experiments.jsonl"
def log(kind, **data):
    rec = dict(when=time.strftime("%Y-%m-%d %H:%M"), lab="scorer",
               kind=kind, **data)
    with open(LEDGER, "a") as f: f.write(json.dumps(rec) + "\n")
    return rec

import yaml
ccfg = yaml.safe_load(open(f"{CNN_RUN}/config.resolved.yaml"))["cnn"]
BASE_RECIPE = dict(          # the frozen r3 recipe = every experiment's
    frozen_through=ccfg["frozen_through"],   # starting point
    epochs=ccfg["epochs"], lr=ccfg["lr"],
    weight_decay=ccfg["weight_decay"], batch=ccfg["batch"],
    neg_per_pos=ccfg["neg_per_pos"], seed=ccfg["seed"],
    input_px=ccfg["input_px"], crop_px=None,   # None = full 160 crop
    loss="bce", focal_gamma=2.0, flag_weight=1.0, aug="geo")
print(f"reference: {GEN} at T={T_ENS}; baseline recipe from "
      f"{os.path.basename(CNN_RUN)}")
print(json.dumps(BASE_RECIPE, indent=2))

# %% ===== CELL 2: data - manifest, crops, flags, frozen OOF, drag panel ====
pcode = lambda n: (re.match(r"(P\d+)", os.path.splitext(os.path.basename(n))[0])
                   or [None, n])[1]
gt = {}
with open(GT_CSV, newline="") as f:
    for r in csv.DictReader(f):
        gt.setdefault(pcode(r["image_name"]), []).append(
            (float(r["x"]), float(r["y"])))

man = [r for r in csv.DictReader(open(f"{UNIV_DIR}/train_manifest-default.csv"))]
rows = [(r["stem"], int(r["row"]), int(r["label"])) for r in man]
scored = [(i, r) for i, r in enumerate(rows) if r[2] != -1]
stems = sorted({r[0] for r in rows})
crops_by_stem = {st: np.load(f"{UNIV_DIR}/frames/{st}.npz")["crop"]
                 for st in stems}
bbox_by_stem  = {st: np.load(f"{UNIV_DIR}/frames/{st}.npz")["bbox"]
                 for st in stems}
idx_of = {}
for k, (i, r) in enumerate(scored): idx_of[(r[0], r[1])] = k
y_all = np.array([r[2] for _, r in scored])
g_all = np.array([r[0] for _, r in scored])
print(f"corpus: {len(scored)} scored candidates, {int(y_all.sum())} pos, "
      f"{len(stems)} frames")

# frozen OOF scores (probe stays frozen in this lab; cnn baseline for EXP 0)
zp = np.load(f"{PROBE_RUN}/oof_scores.npz", allow_pickle=True)
zc = np.load(f"{CNN_RUN}/oof_scores.npz",  allow_pickle=True)
assert (zp["stem"] == zc["stem"]).all() and (zp["y"] == zc["y"]).all()
s_prb_oof, s_cnn_base = zp["s"].astype(np.float64), zc["s"].astype(np.float64)

# GT flags (subtle/submerged) -> flagged positive candidates, for EXP 1.
# Tolerant: looks for any flags csv with gt coords + subtle/submerged cols.
flag_pts = set()
for p in (glob.glob(f"{BASE}/**/gt_flags*.csv", recursive=True) +
          glob.glob(f"{BASE}/**/gt_verified*.csv", recursive=True)):
    try:
        for r in csv.DictReader(open(p)):
            cols = {k.lower(): v for k, v in r.items()}
            if not ("subtle" in cols or "submerged" in cols): break
            if cols.get("subtle") == "1" or cols.get("submerged") == "1":
                xk = "gt_x" if "gt_x" in cols else "x"
                yk = "gt_y" if "gt_y" in cols else "y"
                flag_pts.add((pcode(cols["image_name"]),
                              round(float(cols[xk])), round(float(cols[yk]))))
    except Exception:
        continue
def pt_flagged(st, x, y, tol=5):
    return any(a == st and abs(b-round(x)) <= tol and abs(c-round(y)) <= tol
               for a, b, c in flag_pts)
flagged_rows = set()
for i, (st, row, lab) in enumerate(rows):
    if lab != 1: continue
    x0, y0, x1, y1 = bbox_by_stem[st][row]
    for (x, yy) in gt.get(st, []):
        if x0 <= x <= x1 and y0 <= yy <= y1 and pt_flagged(st, x, yy):
            flagged_rows.add((st, row)); break
print(f"flag file points: {len(flag_pts)} | flagged positive candidates: "
      f"{len(flagged_rows)}" + ("  (EXP 1 blocked: no flags found)"
                                if not flag_pts else ""))

# drag panel from the latest N5 report: CNN_DRAG + SCORED_LOW with weak cnn
fncsv = sorted(glob.glob(f"{BASE}/instruments/*/posthoc/false_negatives.csv"))
assert fncsv, "run N5 first - the drag panel comes from its miss report"
panel = []
for r in csv.DictReader(open(fncsv[-1])):
    if r["cause"] == "CNN_DRAG" or (r["cause"] == "SCORED_LOW"
            and r["q_inc"] and float(r["q_inc"]) < 0.95):
        panel.append((r["stem"], float(r["x"]), float(r["y"]), r["cause"]))
print(f"drag panel: {len(panel)} animals "
      f"({sum(1 for p in panel if p[3]=='CNN_DRAG')} drag, "
      f"{sum(1 for p in panel if p[3]=='SCORED_LOW')} weak-cnn)")

eval92 = sorted(os.path.splitext(os.path.basename(p))[0] for p in
    glob.glob(f"{BASE}/production_store/eval-v3-2026-09/frames/*.npz"))
eval92 = [st for st in eval92 if st not in {"P0380046", "P0420640"}]

def quant(ref, x): return np.searchsorted(np.sort(ref), x, side="right") / len(ref)

def end_to_end(s_ens_vec, T):
    """eval92 row from per-scored-candidate ensemble scores"""
    n_pts = sum(len(gt.get(st, [])) for st in eval92)
    det, tp, fp_t, fp_e, clean = 0, 0, 0, 0, 0
    resc = 0
    for st in eval92:
        B, pts = bbox_by_stem[st], gt.get(st, [])
        hit, nfp = set(), 0
        for j in range(len(B)):
            k = idx_of.get((st, j))
            if k is None or s_ens_vec[k] < T: continue
            x0, y0, x1, y1 = B[j]
            own = [i for i, (x, yy) in enumerate(pts)
                   if x0 <= x <= x1 and y0 <= yy <= y1]
            if own: tp += 1; hit.update(own)
            else: nfp += 1
        det += len(hit)
        if pts: fp_t += nfp
        else: fp_e += nfp; clean += (nfp == 0)
    for st, x, yy, _ in panel:
        B = bbox_by_stem[st]
        for j in range(len(B)):
            k = idx_of.get((st, j))
            if k is None or s_ens_vec[k] < T: continue
            x0, y0, x1, y1 = B[j]
            if x0 <= x <= x1 and y0 <= yy <= y1: resc += 1; break
    return dict(recall=round(det/n_pts, 4), detected=det,
                fp_turtle=fp_t, fp_empty=fp_e,
                precision=round(tp/max(1, tp+fp_t+fp_e), 4),
                clean=f"{clean}/42", panel_rescued=resc)

base_ens = 0.5*(quant(s_prb_oof, s_prb_oof) + quant(s_cnn_base, s_cnn_base))
print("baseline (frozen r3, OOF):",
      json.dumps(end_to_end(base_ens, T_ENS)))

# %% ===== CELL 3: model + training machinery ================================
import torch, torch.nn as nn
from torchvision.models import inception_v3, Inception_V3_Weights
from torchvision.transforms import v2 as T2

device = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def build_model(frozen_through):
    m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    m.aux_logits = False; m.AuxLogits = None
    m.fc = nn.Linear(2048, 1)
    frozen = frozen_through not in (None, "none")
    for name, child in m.named_children():
        for p in child.parameters():
            p.requires_grad = not frozen or name == "fc"
        if name == frozen_through: frozen = False
    return m.to(device)

PHOTO = T2.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.3)
def to_batch(crops_u8, R, train=False):
    x = torch.from_numpy(np.ascontiguousarray(crops_u8)).permute(0, 3, 1, 2)
    if R["crop_px"]:
        c = R["crop_px"]; o = (x.shape[-1] - c)//2
        x = x[..., o:o+c, o:o+c]
    if train:
        x = torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(2, 3))
        if torch.rand(1) < 0.5: x = torch.flip(x, dims=(3,))
        if R["aug"] == "photo": x = PHOTO(x)
    x = x.float().div_(255)
    x = torch.nn.functional.interpolate(x, size=R["input_px"],
        mode="bicubic", align_corners=False).clamp_(0, 1)
    return x.sub_(MEAN.to(x)).div_(STD.to(x))

def make_loss(R, yi, wi):
    pw = (yi == 0).sum() / max(1, (yi == 1).sum())
    base_w = np.where(yi == 1, pw, 1.0) * wi
    W = torch.tensor(base_w, dtype=torch.float32, device=device)
    def f(logits, targets, idx):
        t = targets.float()
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, t, reduction="none")
        if R["loss"] == "focal":
            p = torch.sigmoid(logits)
            bce = ((1 - torch.where(t > 0, p, 1 - p)) ** R["focal_gamma"]) * bce
        return (bce * W[idx]).mean()
    return f

def sample_train(train_stems, R, rng):
    pos = [(i, r) for i, r in enumerate(rows)
           if r[0] in train_stems and r[2] == 1]
    neg = [(i, r) for i, r in enumerate(rows)
           if r[0] in train_stems and r[2] == 0]
    n_take = min(len(neg), R["neg_per_pos"] * len(pos))
    probe_s = {}
    for k, (i, r) in enumerate(scored): probe_s[i] = s_prb_oof[k]
    neg.sort(key=lambda t: -probe_s.get(t[0], 0.0))
    hard = neg[:n_take//2]; rest = neg[n_take//2:]
    rand = [rest[k] for k in rng.choice(len(rest),
            size=min(len(rest), n_take-len(hard)), replace=False)]
    take = hard + rand
    ids = [(r[0], r[1]) for _, r in pos + take]
    yi = np.array([1]*len(pos) + [0]*len(take))
    wi = np.array([R["flag_weight"] if (r[0], r[1]) in flagged_rows else 1.0
                   for _, r in pos] + [1.0]*len(take))
    return ids, yi, wi

def train_one(R, ids, yi, wi, tag=""):
    m = build_model(R["frozen_through"])
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                            lr=R["lr"], weight_decay=R["weight_decay"])
    lossf = make_loss(R, yi, wi)
    order = np.arange(len(ids)); rng = np.random.default_rng(R["seed"])
    m.train()
    for ep in range(R["epochs"]):
        rng.shuffle(order); tot = 0.0
        for i in range(0, len(order), R["batch"]):
            idx = order[i:i+R["batch"]]
            x = to_batch(np.stack([crops_by_stem[ids[j][0]][ids[j][1]]
                                   for j in idx]), R, train=True).to(device)
            yb = torch.from_numpy(yi[idx]).to(device)
            ib = torch.from_numpy(idx).to(device)
            opt.zero_grad()
            l = lossf(m(x).squeeze(1), yb, ib); l.backward(); opt.step()
            tot += l.item()*len(idx)
        print(f"  {tag} ep {ep+1}/{R['epochs']} loss {tot/len(order):.4f}")
    return m

@torch.no_grad()
def score_ids(m, R, ids):
    m.eval(); out = np.zeros(len(ids), np.float32)
    for i in range(0, len(ids), R["batch"]):
        x = to_batch(np.stack([crops_by_stem[s][r] for s, r in
                               ids[i:i+R["batch"]]]), R).to(device)
        out[i:i+len(x)] = torch.sigmoid(m(x).squeeze(1)).cpu().numpy()
    return out
print("machinery ready on", device)

# %% ===== CELL 4: train_and_measure(delta) ==================================
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

def train_and_measure(name, **delta):
    R = dict(BASE_RECIPE); R.update(delta)
    if R["flag_weight"] != 1.0 and not flagged_rows:
        raise RuntimeError("flag experiment blocked: no GT flags loaded")
    xdir = f"{LABD}/x-{name}"; os.makedirs(xdir, exist_ok=True)
    splits = list(GroupKFold(5).split(np.zeros(len(scored)), groups=g_all))
    oof = np.full(len(scored), np.nan, np.float32)
    rng = np.random.default_rng(R["seed"])
    for f, (tr, te) in enumerate(splits):
        fpath = f"{xdir}/fold_{f}.npz"
        if os.path.exists(fpath):
            oof[te] = np.load(fpath)["s"]; print(f"fold {f}: cached"); continue
        ids, yi, wi = sample_train(set(g_all[tr]), R, rng)
        print(f"fold {f}: train {len(ids)} ({int(yi.sum())} pos, "
              f"{int((wi>1).sum())} upweighted)")
        m = train_one(R, ids, yi, wi, tag=f"[{name} f{f}]")
        s = score_ids(m, R, [(scored[k][1][0], scored[k][1][1]) for k in te])
        np.savez_compressed(fpath, s=s); oof[te] = s
        del m; torch.cuda.empty_cache()
    assert not np.isnan(oof).any()
    np.savez_compressed(f"{xdir}/oof.npz", s=oof, y=y_all,
                        stem=g_all.astype("U16"))
    auc = roc_auc_score(y_all, oof.astype(np.float64))
    ens = 0.5*(quant(s_prb_oof, s_prb_oof) +
               quant(oof.astype(np.float64), oof.astype(np.float64)))
    row = end_to_end(ens, T_ENS)
    junk99 = float(np.percentile(oof[y_all == 0], 99))
    print(f"\n[{name}] cnn OOF AUC {auc:.4f} | junk p99 {junk99:.3f}")
    print(f"[{name}] end-to-end at T={T_ENS}: {json.dumps(row)}")
    log("cnn_experiment", name=name, delta=delta, cnn_auc=round(auc, 4),
        junk_p99=round(junk99, 4), **row)
    return row

print("train_and_measure ready - each run is 5 fine-tunes (resumable)")

# %% ===== CELL 5: EXP 0 - ensemble weight sweep (FREE, run first) ===========
# No training: re-combine the FROZEN OOF scores at different weights.
# Reports, per weight, the row at the threshold matching precision ~0.93,
# plus panel rescues. Sets the bar every training experiment must beat.
q_p = quant(s_prb_oof, s_prb_oof); q_c = quant(s_cnn_base, s_cnn_base)
print(f"{'w_probe':>8} {'T@p.93':>8} {'recall':>7} {'det':>4} {'prec':>6} "
      f"{'clean':>6} {'panel':>6}")
for w in [0.50, 0.55, 0.60, 0.65, 0.70, 0.80]:
    s = w*q_p + (1-w)*q_c
    best = None
    for T in np.arange(0.95, 0.9995, 0.0005):
        r = end_to_end(s, T)
        if r["precision"] >= 0.93 and (best is None
                or r["detected"] > best[1]["detected"]):
            best = (T, r)
    if best:
        T, r = best
        print(f"{w:8.2f} {T:8.4f} {r['recall']:7.3f} {r['detected']:4d} "
              f"{r['precision']:6.3f} {r['clean']:>6} {r['panel_rescued']:6d}")
        log("ensemble_weight", w_probe=w, T=round(float(T), 4), **r)
print("\n(w=0.50 is the frozen instrument; anything better is free)")

# %% ===== CELL 6: EXP 1 - flag-aware positive weighting =====================
# train_and_measure("flagw3", flag_weight=3.0)

# %% ===== CELL 7: EXP 2 - focal loss ========================================
# train_and_measure("focal2", loss="focal", focal_gamma=2.0)

# %% ===== CELL 8: EXP 3 - photometric augmentation ==========================
# train_and_measure("photo", aug="photo")

# %% ===== CELL 9: EXP 4 - unfreeze deeper ===================================
# train_and_measure("unfreeze6a", frozen_through="Mixed_6a")

# %% ===== CELL 10: EXP 5 - tighter crop for the CNN =========================
# train_and_measure("crop96", crop_px=96)
