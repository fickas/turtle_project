# ============================================================================
# MIGRATE IMAGES - one-time reorganization (run as Colab cells, in order)
#
# From: three status-named folders (labeled-images/raw_images, non_turtles,
#       unreviewed) whose names encode judgments that change.
# To:   an immutable store organized by acquisition - images/<flight>/ -
#       plus ONE status table, frame_status.csv, as the single source of
#       truth for review state.
#
# Principles: folders encode facts that never change (flight); tables
# encode judgments that do (reviewed / turtle / empty). Files are COPIED,
# not moved - the legacy folders stay untouched until a full generation
# has run clean against the new layout; delete them by hand after that.
#
# Cells: 1 scan + plan | 2 copy | 3 build frame_status.csv | 4 reconcile
# ============================================================================

# %% ===== CELL 1: scan + plan ===============================================
import os, glob, re, csv, json
from collections import Counter

BASE = "/content/drive/MyDrive/salt_marsh/turtles/from_mass"
LEGACY = [f"{BASE}/labeled-images/raw_images", f"{BASE}/non_turtles",
          f"{BASE}/unreviewed"]
IMG_ROOT = f"{BASE}/images"

def canon(name):
    """canonical stem: P-code only; strips ' (1)' download suffixes etc."""
    m = re.match(r"(P\d+)", os.path.splitext(os.path.basename(name))[0])
    return m.group(1) if m else None

plan, refused, collide = {}, [], []
for d in LEGACY:
    for p in sorted(glob.glob(f"{d}/*.JPG") + glob.glob(f"{d}/*.jpg")):
        b = os.path.basename(p)
        if b.lower().startswith("annotated"):
            refused.append(p); continue
        st = canon(b)
        if st is None:
            refused.append(p); continue
        flight = st[:4]                       # P038 / P042 = acquisition
        if st in plan and os.path.getsize(p) != os.path.getsize(plan[st]):
            collide.append((st, plan[st], p)); continue
        plan.setdefault(st, p)

print(f"plan: {len(plan)} unique frames -> images/<flight>/")
print("by flight:", dict(Counter(canon(s)[:4] for s in plan)))
print(f"refused (annotated_*/unparseable): {len(refused)}")
for p in refused[:10]: print("  refused:", p)
if collide:
    print(f"\nWARNING {len(collide)} same-stem files with DIFFERENT sizes - "
          f"resolve by hand before cell 2:")
    for st, a, b in collide:
        print(f"  {st}:\n    {a}\n    {b}")
assert not collide, "duplicate stems with different content - see above"

# %% ===== CELL 2: copy into images/<flight>/ ================================
import shutil, time
n_new = 0
for st, src in sorted(plan.items()):
    dst_dir = f"{IMG_ROOT}/{st[:4]}"
    os.makedirs(dst_dir, exist_ok=True)
    dst = f"{dst_dir}/{st}.JPG"               # canonical name, no suffixes
    if os.path.exists(dst):
        continue
    shutil.copy2(src, dst); n_new += 1
    if n_new % 50 == 0: print(f"  copied {n_new} ...")
print(f"copied {n_new} new files; "
      f"{len(plan) - n_new} were already in place")
print("legacy folders are untouched - delete them by hand only after a "
      "full generation runs clean on the new layout")

# %% ===== CELL 3: build frame_status.csv ====================================
# status:     turtle | empty | unreviewed      (the judgment, mutable)
# provenance: blind | assisted | -             (how the judgment was made)
# Sources: the GT ledger (turtle frames), the eval92 store (blind-verified
# set incl. its 42 empties), the September production review (assisted).
GT_CSV = f"{BASE}/training_v3/gt_v3_points.csv"
OUT_CSV = f"{BASE}/frame_status.csv"

gt_stems = set()
with open(GT_CSV, newline="") as f:
    for r in csv.DictReader(f): gt_stems.add(canon(r["image_name"]))
eval92 = {os.path.splitext(os.path.basename(p))[0] for p in
          glob.glob(f"{BASE}/production_store/eval-v3-2026-09/frames/*.npz")}
prod_reviewed = set()
for d in glob.glob(f"{BASE}/production_store/*/frames"):
    if "eval-v3" in d: continue
    for p in glob.glob(f"{d}/*.npz"):
        prod_reviewed.add(canon(os.path.basename(p)))

if os.path.exists(OUT_CSV):
    bak = OUT_CSV.replace(".csv", f".bak-{time.strftime('%Y%m%d-%H%M')}.csv")
    shutil.copy2(OUT_CSV, bak); print("backed up existing table to", bak)
rows = []
for st in sorted(plan):
    if st in gt_stems:
        status = "turtle"
        prov = "blind" if st in eval92 else "assisted"
    elif st in eval92:
        status, prov = "empty", "blind"
    elif st in prod_reviewed:
        status, prov = "empty", "assisted"     # Sept review: no clicks
    else:
        status, prov = "unreviewed", "-"
    rows.append([st, st[:4], status, prov, time.strftime("%Y-%m-%d")])
with open(OUT_CSV, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["stem", "flight", "status", "provenance", "updated"])
    w.writerows(rows)
print(f"{OUT_CSV}: {len(rows)} rows")
from collections import Counter
print(Counter((r[2], r[3]) for r in rows))

# %% ===== CELL 4: reconcile =================================================
# Every stem in exactly one place; counts against the known populations.
store = {os.path.splitext(os.path.basename(p))[0]
         for p in glob.glob(f"{IMG_ROOT}/*/*.JPG")}
tab = {r[0] for r in rows}
assert store == tab, (f"store/table mismatch: "
    f"{sorted(store - tab)[:5]} vs {sorted(tab - store)[:5]}")
c = Counter(r[2] for r in rows)
print(f"images/: {len(store)} files | table: {len(tab)} rows | MATCH")
print(f"turtle {c['turtle']} (expect 88) | empty {c['empty']} "
      f"(expect ~473 = 42 blind + ~431 assisted) | "
      f"unreviewed {c['unreviewed']}")
print("\nMigration complete. The notebooks' find_img already searches "
      "images/*/ first, legacy folders second, so nothing breaks either way.")
