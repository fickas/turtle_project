# ============================================================================
# N3 - TRAIN CNN   (pipeline notebook 3 of 6; see PIPELINE.md)
#
# Inception-v3 fine-tune on the SAME training manifest N2 used, so the two
# scorers never disagree about labels. Grouped 5-fold out-of-fold pass
# (5 fine-tunes, resumable per fold), then a final fit on everything and a
# stamped bundle.
#
# Inputs : instruments/registry.json  (universe tag, written by N1)
#          universes/<tag>/frames/    (crops)
#          universes/<tag>/train_manifest-default.csv  (or N5 manifest)
# Outputs: runs/cnn-<GEN>-<date>/  cnn.pt, config.resolved.yaml,
#                                  oof_scores.npz, fold_*.npz (resume state)
# Cells:
#   CELL 1: config
#   CELL 2: dataset from manifest
#   CELL 3: environment + model builder
#   CELL 4: grouped out-of-fold pass (5 fine-tunes; resumable)
#   CELL 5: final fit on all frames
#   CELL 6: stamp bundle
# ============================================================================

# %% ===== CELL 1: config =====================================================
import os, time, json

BASE = "/content/drive/MyDrive/salt_marsh/turtles/clean_data"
GEN  = "r3"
TRAIN_FRAME_SET = "labeled130"

reg = json.load(open(f"{BASE}/instruments/registry.json"))
assert TRAIN_FRAME_SET in reg.get(GEN, {}).get("universes", {}), \
    f"no {TRAIN_FRAME_SET} universe registered for {GEN} - run N1 first"
UNIV_TAG = reg[GEN]["universes"][TRAIN_FRAME_SET]
UNIV_DIR = f"{BASE}/universes/{UNIV_TAG}"
RUN_ID   = f"cnn-{GEN}-{time.strftime('%Y-%m-%d')}"
RUN_DIR  = f"{BASE}/runs/{RUN_ID}"
os.makedirs(RUN_DIR, exist_ok=True)

TRAIN_MANIFEST = None     # same rule as N2: None -> the default ledger join
                          # that N2 wrote into the universe folder

# --- recipe: fixed, no best-epoch selection (the 08-20 leak lesson) --------
FROZEN_THROUGH = "Mixed_6e"   # freeze stem through this block; train the rest
CNN_IN   = 299                # bicubic upsample from 160-px crops
EPOCHS   = 12                 # CONFIRM vs runs/inception-v3-2026-09-24_3/
LR       = 3e-4               # CONFIRM    config.resolved.yaml - if the yaml
WEIGHT_DECAY = 1e-2           # CONFIRM    disagrees, the yaml wins
NEG_PER_POS  = 15             # CONFIRM  (hard-negative-biased subsample)
BATCH    = 64
N_FOLDS  = 5
SEED     = 20261218           # fixes the negative subsample + fold split
print(f"{RUN_ID}  on  {UNIV_TAG}")

# %% ===== CELL 2: dataset from manifest =====================================
# All positives; negatives subsampled NEG_PER_POS:1 per fold's training side,
# biased toward hard ones using N2's probe OOF scores when available.
# OOF SCORING is over ALL candidates on held-out frames - subsampling shapes
# only what each fold trains on, never what it scores.
import numpy as np, csv, glob, os

MANIFEST_CSV = TRAIN_MANIFEST or f"{UNIV_DIR}/train_manifest-default.csv"
man = [r for r in csv.DictReader(open(MANIFEST_CSV))]
stems = sorted({r["stem"] for r in man})
print(f"manifest: {len(man)} candidates on {len(stems)} frames")

crops_by_stem, rows_by_stem = {}, {}
for st in stems:
    z = np.load(f"{UNIV_DIR}/frames/{st}.npz")
    crops_by_stem[st] = z["crop"]
rows = [(r["stem"], int(r["row"]), int(r["label"])) for r in man]
labs = np.array([r[2] for r in rows])
print(f"pos {int((labs==1).sum())}  neg {int((labs==0).sum())}  "
      f"excluded {int((labs==-1).sum())}")

# hard-negative bias: probe OOF score per candidate, if N2's run is findable
probe_oof = {}
_cands = sorted(glob.glob(f"{BASE}/runs/probe-{GEN}-*/oof_scores.npz"))
if _cands:
    _z = np.load(_cands[-1], allow_pickle=True)
    # N2 saved rows in manifest order over labels != -1; rebuild that order
    _keep = [(i, r) for i, r in enumerate(rows) if r[2] != -1]
    assert len(_keep) == len(_z["s"]), "probe oof / manifest row mismatch"
    for (i, r), s in zip(_keep, _z["s"]):
        probe_oof[i] = float(s)
    print(f"hard-negative bias from {os.path.basename(os.path.dirname(_cands[-1]))}")
else:
    print("no probe OOF found - negatives sampled uniformly")

# %% ===== CELL 3: environment + model builder ===============================
import torch, torch.nn as nn
import numpy as np
from torchvision.models import inception_v3, Inception_V3_Weights
from torchvision.transforms import v2 as T

device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda", "GPU runtime required"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def build_model():
    m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    m.aux_logits = False
    m.AuxLogits = None
    m.fc = nn.Linear(2048, 1)
    frozen = True
    for name, child in m.named_children():
        for p in child.parameters():
            p.requires_grad = not frozen or name == "fc"
        if name == FROZEN_THROUGH:
            frozen = False
    n_tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"trainable params: {n_tr/1e6:.1f}M (frozen through {FROZEN_THROUGH})")
    return m.to(device)

AUG = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip()])

def to_batch(crops_u8, train=False):
    x = torch.from_numpy(np.ascontiguousarray(crops_u8)).permute(0, 3, 1, 2)
    if train:
        k = int(torch.randint(0, 4, (1,)))
        x = AUG(torch.rot90(x, k, dims=(2, 3)))
    x = x.float().div_(255)
    x = torch.nn.functional.interpolate(x, size=CNN_IN, mode="bicubic",
                                        align_corners=False).clamp_(0, 1)
    return x.sub_(MEAN.to(x)).div_(STD.to(x))

def train_one(model, Xi, yi, epochs=EPOCHS, log=""):
    """Xi: list of (stem,row) ids; yi: labels array. Fixed epochs, no
    early stopping, no best-epoch selection."""
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR, weight_decay=WEIGHT_DECAY)
    pw = torch.tensor([(yi == 0).sum() / max(1, (yi == 1).sum())],
                      device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    order = np.arange(len(Xi))
    rng = np.random.default_rng(SEED)
    model.train()
    for ep in range(epochs):
        rng.shuffle(order)
        tot = 0.0
        for i in range(0, len(order), BATCH):
            idx = order[i:i+BATCH]
            crops = np.stack([crops_by_stem[Xi[j][0]][Xi[j][1]] for j in idx])
            x = to_batch(crops, train=True).to(device)
            yb = torch.from_numpy(yi[idx].astype(np.float32)).to(device)
            opt.zero_grad()
            loss = lossf(model(x).squeeze(1), yb)
            loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        print(f"  {log} epoch {ep+1}/{epochs}  loss {tot/len(order):.4f}")
    return model

@torch.no_grad()
def score_ids(model, ids):
    model.eval()
    out = np.zeros(len(ids), np.float32)
    for i in range(0, len(ids), BATCH):
        crops = np.stack([crops_by_stem[s][r] for s, r in ids[i:i+BATCH]])
        x = to_batch(crops).to(device)
        out[i:i+len(ids[i:i+BATCH])] = torch.sigmoid(
            model(x).squeeze(1)).cpu().numpy()
    return out

def sample_train_ids(train_stems, rng):
    """All positives + NEG_PER_POS:1 negatives (hard-biased) from the
    given frames. Excluded (-1) rows never enter."""
    pos = [(i, r) for i, r in enumerate(rows)
           if r[0] in train_stems and r[2] == 1]
    neg = [(i, r) for i, r in enumerate(rows)
           if r[0] in train_stems and r[2] == 0]
    n_take = min(len(neg), NEG_PER_POS * len(pos))
    if probe_oof:   # hardest negatives by probe OOF score, plus random tail
        neg.sort(key=lambda t: -probe_oof.get(t[0], 0.0))
        hard = neg[:n_take // 2]
        rest = neg[n_take // 2:]
        rand = [rest[k] for k in rng.choice(len(rest),
                 size=min(len(rest), n_take - len(hard)), replace=False)]
        take = hard + rand
    else:
        take = [neg[k] for k in rng.choice(len(neg), size=n_take,
                                           replace=False)]
    ids = [(r[0], r[1]) for _, r in pos + take]
    y = np.array([1]*len(pos) + [0]*len(take))
    return ids, y

# %% ===== CELL 4: grouped out-of-fold pass (resumable per fold) =============
from sklearn.model_selection import GroupKFold
import numpy as np

scored = [(i, r) for i, r in enumerate(rows) if r[2] != -1]
g = np.array([r[0] for _, r in scored])
oof = np.full(len(scored), np.nan, np.float32)

splits = list(GroupKFold(N_FOLDS).split(np.zeros(len(scored)), groups=g))
rng = np.random.default_rng(SEED)
for f, (tr, te) in enumerate(splits):
    fpath = f"{RUN_DIR}/fold_{f}.npz"
    if os.path.exists(fpath):
        oof[te] = np.load(fpath)["s"]
        print(f"fold {f}: cached"); continue
    train_stems = set(g[tr])
    ids, yi = sample_train_ids(train_stems, rng)
    print(f"fold {f}: train {len(ids)} ({int(yi.sum())} pos) | "
          f"score {len(te)} candidates on {len(set(g[te]))} frames")
    m = build_model()
    train_one(m, ids, yi, log=f"fold {f}")
    s = score_ids(m, [(rows[i][0], rows[i][1]) for i, _ in
                      [scored[k] for k in te]])
    np.savez_compressed(fpath, s=s, te=te)
    oof[te] = s
    del m; torch.cuda.empty_cache()

assert not np.isnan(oof).any(), "incomplete folds - rerun this cell"
y_all = np.array([r[2] for _, r in scored])
from sklearn.metrics import roc_auc_score
print(f"\nCNN OOF AUC: {roc_auc_score(y_all, oof):.4f}")
print(f"positives - median {np.median(oof[y_all==1]):.4f}, "
      f"10th pct {np.percentile(oof[y_all==1], 10):.4f}")
print(f"negatives - median {np.median(oof[y_all==0]):.4f}, "
      f"99th pct {np.percentile(oof[y_all==0], 99):.4f}")

# %% ===== CELL 5: final fit on all frames ===================================
rng = np.random.default_rng(SEED + 1)
ids, yi = sample_train_ids(set(stems), rng)
print(f"final fit: {len(ids)} crops ({int(yi.sum())} pos)")
final_model = build_model()
train_one(final_model, ids, yi, log="final")

# %% ===== CELL 6: stamp bundle ==============================================
import hashlib, yaml
from sklearn.metrics import roc_auc_score

art = f"{RUN_DIR}/cnn.pt"
torch.save(final_model.state_dict(), art)
sha = hashlib.sha256(open(art, "rb").read()).hexdigest()
np.savez_compressed(f"{RUN_DIR}/oof_scores.npz", s=oof, y=y_all,
                    stem=np.array([r[0] for _, r in scored], dtype="U16"))
cfg = dict(
    run=dict(id=RUN_ID, note=f"gen-{GEN} CNN refit on {UNIV_TAG}",
             written=time.strftime("%Y-%m-%d %H:%M")),
    tags=dict(score_tag=RUN_ID, sam_tag=UNIV_TAG.split("__")[0],
              univ_tag=UNIV_TAG),
    cnn=dict(arch="inception_v3", frozen_through=FROZEN_THROUGH,
             input_px=CNN_IN, epochs=EPOCHS, lr=LR,
             weight_decay=WEIGHT_DECAY, batch=BATCH,
             neg_per_pos=NEG_PER_POS, seed=SEED,
             artifact_sha256=sha,
             oof_auc=float(roc_auc_score(y_all, oof))),
    crop=dict(side_px=int(UNIV_TAG.split("_s")[-1]), centering="bbox_center"),
    manifest=os.path.basename(MANIFEST_CSV), folds=N_FOLDS)
with open(f"{RUN_DIR}/config.resolved.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print(f"stamped: {RUN_DIR}\n  cnn.pt sha256 {sha[:16]}...")
print(f"\nN3 complete. N4 consumes probe-{GEN}-*/oof_scores.npz + "
      f"{RUN_ID}/oof_scores.npz.")
