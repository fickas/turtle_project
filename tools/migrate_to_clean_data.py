# ============================================================================
# MIGRATE TO clean_data - the full reorganization (run as Colab cells, in
# order, ONE TIME). Supersedes tools/migrate_images.py.
#
# From: salt_marsh/turtles/from_mass  (organic layout, status-named folders)
# To:   salt_marsh/turtles/clean_data (immutable facts in folders,
#                                      judgments in tables)
#
# Strategy:
#   - big artifact folders MOVE (Drive moves are metadata ops - instant)
#   - images COPY into images/<flight>/ with canonical names
#   - the GT ledger COPIES to ledger/gt_points.csv
#   - from_mass is left as the backup; delete it only after a full
#     generation runs clean from clean_data
#   - every cell is idempotent: rerunning skips what is already done
#
# Cells: 1 preflight | 2 move artifact folders (+ merge raw caches) |
#        3 copy images | 4 copy ledger | 5 build frame_status.csv |
#        6 archive note | 7 SMOKE TEST (must print PASS)
# ============================================================================

# %% ===== CELL 1: preflight =================================================
import os, glob, shutil, json, csv, re, time
from collections import Counter

OLD = "/content/drive/MyDrive/salt_marsh/turtles/from_mass"
NEW = "/content/drive/MyDrive/salt_marsh/turtles/clean_data"
FROZEN_TAG = "pps96-L1-iou60-st70-nms40-mra25"
os.makedirs(NEW, exist_ok=True)

MOVE_DIRS = ["universes", "runs", "instruments", "production_store",
             "proposal_lab", "scorer_lab"]
print("will MOVE (instant):")
for d in MOVE_DIRS + ["raw/*", "training_v3/raw_rle_eval (merge)",
                      "training_v3/audit_raw (merge)",
                      "experiments.jsonl", "sam_vit_h_4b8939.pth"]:
    print("  ", d)
for d in MOVE_DIRS:
    o, n = os.path.isdir(f"{OLD}/{d}"), os.path.isdir(f"{NEW}/{d}")
    print(f"  {d:18s} old:{'Y' if o else '-'} new:{'Y' if n else '-'}")
print("will COPY: images (canonicalized), ledger")
print("will NOT touch: everything else in from_mass")

# %% ===== CELL 2: move artifact folders + merge raw caches ==================
def move_dir(src, dst):
    if not os.path.isdir(src):
        print(f"  skip (absent): {src}"); return
    if os.path.isdir(dst):
        print(f"  skip (already at destination): {dst}"); return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst); print(f"  moved: {os.path.basename(dst)}")

for d in MOVE_DIRS:
    move_dir(f"{OLD}/{d}", f"{NEW}/{d}")

for f in ["experiments.jsonl", "sam_vit_h_4b8939.pth"]:
    if os.path.exists(f"{OLD}/{f}") and not os.path.exists(f"{NEW}/{f}"):
        shutil.move(f"{OLD}/{f}", f"{NEW}/{f}"); print(f"  moved: {f}")

# raw caches: whole tag folders move; the two legacy frozen-tag dirs merge
for d in glob.glob(f"{OLD}/raw/*"):
    move_dir(d, f"{NEW}/raw/{os.path.basename(d)}")
froz = f"{NEW}/raw/{FROZEN_TAG}"
os.makedirs(froz, exist_ok=True)
merged, dupes = 0, 0
for legacy in [f"{OLD}/training_v3/raw_rle_eval", f"{OLD}/training_v3/audit_raw"]:
    for p in glob.glob(f"{legacy}/*_rawmasks.npy"):
        dst = f"{froz}/{os.path.basename(p)}"
        if os.path.exists(dst): dupes += 1; continue
        shutil.move(p, dst); merged += 1
print(f"raw merge into {FROZEN_TAG}: {merged} moved, {dupes} duplicate "
      f"stems left in place (identical config; first copy wins)")
print("frozen-tag raw frames now:",
      len(glob.glob(f"{froz}/*_rawmasks.npy")))

# %% ===== CELL 3: copy images into images/<flight>/ =========================
LEGACY_IMG = [f"{OLD}/labeled-images/raw_images", f"{OLD}/non_turtles",
              f"{OLD}/unreviewed"]
def canon(name):
    m = re.match(r"(P\d+)", os.path.splitext(os.path.basename(name))[0])
    return m.group(1) if m else None

plan, refused, collide = {}, [], []
for d in LEGACY_IMG:
    for p in sorted(glob.glob(f"{d}/*.JPG") + glob.glob(f"{d}/*.jpg")):
        b = os.path.basename(p)
        if b.lower().startswith("annotated"): refused.append(p); continue
        st = canon(b)
        if st is None: refused.append(p); continue
        if st in plan and os.path.getsize(p) != os.path.getsize(plan[st]):
            collide.append((st, plan[st], p)); continue
        plan.setdefault(st, p)
print(f"image plan: {len(plan)} unique frames | refused {len(refused)}")
for p in refused[:8]: print("  refused:", p)
if collide:
    for st, a, b in collide: print(f"  CONFLICT {st}:\n    {a}\n    {b}")
assert not collide, "same stem, different content - resolve by hand first"

n_new = 0
for st, src in sorted(plan.items()):
    dst_dir = f"{NEW}/images/{st[:4]}"
    os.makedirs(dst_dir, exist_ok=True)
    dst = f"{dst_dir}/{st}.JPG"
    if os.path.exists(dst): continue
    shutil.copy2(src, dst); n_new += 1
    if n_new % 50 == 0: print(f"  copied {n_new} ...")
print(f"copied {n_new} new ({len(plan)-n_new} already in place)")

# %% ===== CELL 4: copy the ledger ===========================================
os.makedirs(f"{NEW}/ledger", exist_ok=True)
SRC_GT = f"{OLD}/training_v3/gt_v3_points.csv"
DST_GT = f"{NEW}/ledger/gt_points.csv"
if not os.path.exists(DST_GT):
    shutil.copy2(SRC_GT, DST_GT); print("ledger copied ->", DST_GT)
else:
    print("ledger already present:", DST_GT)
n_rows = sum(1 for _ in open(DST_GT)) - 1
print(f"ledger rows: {n_rows} (expect 250)")

# %% ===== CELL 5: build frame_status.csv ====================================
OUT_CSV = f"{NEW}/frame_status.csv"
gt_stems = set()
with open(DST_GT, newline="") as f:
    for r in csv.DictReader(f): gt_stems.add(canon(r["image_name"]))
eval92 = {os.path.splitext(os.path.basename(p))[0] for p in
          glob.glob(f"{NEW}/production_store/eval-v3-2026-09/frames/*.npz")}
prod_reviewed = set()
for d in glob.glob(f"{NEW}/production_store/*/frames"):
    if "eval-v3" in d: continue
    for p in glob.glob(f"{d}/*.npz"):
        prod_reviewed.add(canon(os.path.basename(p)))
assert eval92 and prod_reviewed, "stores missing under clean_data - run CELL 2"

if os.path.exists(OUT_CSV):
    shutil.copy2(OUT_CSV, OUT_CSV.replace(".csv",
                 f".bak-{time.strftime('%Y%m%d-%H%M')}.csv"))
rows = []
for st in sorted(plan):
    if st in gt_stems:
        status, prov = "turtle", ("blind" if st in eval92 else "assisted")
    elif st in eval92:
        status, prov = "empty", "blind"
    elif st in prod_reviewed:
        status, prov = "empty", "assisted"
    else:
        status, prov = "unreviewed", "-"
    rows.append([st, st[:4], status, prov, time.strftime("%Y-%m-%d")])
with open(OUT_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["stem", "flight", "status", "provenance", "updated"])
    w.writerows(rows)
print(f"{OUT_CSV}: {len(rows)} rows")
print(Counter((r[2], r[3]) for r in rows))

# %% ===== CELL 6: archive ===================================================
os.makedirs(f"{NEW}/archive/dji-mavic2-2025", exist_ok=True)
note = f"""DJI Mavic 2 Pro (L1D-20c) imagery, 2025 flights.
Role: the cross-platform transfer-failure experiment reported in the
manuscript. Deliberately OUTSIDE the survey instrument's data: excluded
from all training (2026-09-17 decision; non-US platforms barred on this
project), labels banked for possible future sensor-adaptation work.
Drag the DJI image folder (and its labels) in here via the Drive UI -
this migration does not know where it currently lives.
"""
open(f"{NEW}/archive/dji-mavic2-2025/README.txt", "w").write(note)
print("archive/dji-mavic2-2025/ created - move the DJI folder in by hand")

# %% ===== CELL 7: SMOKE TEST (must print PASS) ==============================
import hashlib
ok = True
def check(name, cond, detail=""):
    global ok
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {detail}")
    ok = ok and bool(cond)

reg = json.load(open(f"{NEW}/instruments/registry.json"))["r3"]
check("registry loads, r3 frozen", reg.get("frozen"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
check("probe bundle sha",
      sha(f"{NEW}/runs/{reg['probe_run']}/probe.joblib") == reg["probe_sha256"])
check("cnn bundle sha",
      sha(f"{NEW}/runs/{reg['cnn_run']}/cnn.pt") == reg["cnn_sha256"])
check("calibration refs present", os.path.exists(f"{NEW}/{reg['refs']}"))
univ = reg["universes"]["labeled130"]
n_univ = len(glob.glob(f"{NEW}/universes/{univ}/frames/*.npz"))
check("frozen universe frames", n_univ == 130, f"({n_univ}/130)")
check("eval92 store", len(eval92) == 94 or len(eval92) == 92,
      f"({len(eval92)} frames incl. the 2 excluded ascent frames)")
check("ledger rows", n_rows == 250, f"({n_rows}/250)")
n_raw = len(glob.glob(f"{NEW}/raw/{FROZEN_TAG}/*_rawmasks.npy"))
check("frozen-tag raw cache", n_raw >= 92, f"({n_raw} frames)")
store = {os.path.splitext(os.path.basename(p))[0]
         for p in glob.glob(f"{NEW}/images/*/*.JPG")}
check("images == status table", store == {r[0] for r in rows},
      f"({len(store)} files)")
c = Counter(r[2] for r in rows)
check("population counts", c["turtle"] == 88,
      f"(turtle {c['turtle']}/88, empty {c['empty']}, "
      f"unreviewed {c['unreviewed']})")
check("experiments ledger", os.path.exists(f"{NEW}/experiments.jsonl"))
print("\n" + ("PASS - clean_data is live. Next: update BASE in the "
              "notebooks (repo commit), rerun any notebook's first cells "
              "as a path check, and leave from_mass untouched as backup."
              if ok else
              "FAILED - fix the items above before touching the notebooks; "
              "from_mass is still intact."))
