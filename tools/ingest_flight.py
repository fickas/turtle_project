# ============================================================================
# INGEST A NEW FLIGHT - run once per arriving image set (Colab cells)
#
# Turns a folder of raw survey JPEGs into a properly installed flight:
#   images/<FLIGHT>/ (canonical names)  +  frame_status.csv rows
#   (status=unreviewed)  +  an altitude audit for exclusion decisions.
#
# After this, scoring the flight is N6's apply section with
# FLIGHT = "<this flight>"; review in the app; verdicts update the
# register. No other setup exists or is needed.
#
# Cells: 1 config | 2 copy + canonicalize | 3 register in frame_status |
#        4 altitude audit (Parrot XMP) | 5 summary
# ============================================================================

# %% ===== CELL 1: config =====================================================
import os, glob, re, csv, shutil, time
from collections import Counter

BASE   = "/content/drive/MyDrive/salt_marsh/turtles/clean_data"
SRC    = "/content/drive/MyDrive/<wherever-the-new-JPEGs-landed>"   # EDIT
FLIGHT = "survey2-2027xxxx"                                         # EDIT
# FLIGHT naming: short, unique, sortable - e.g. survey2-20270615.
# It becomes the folder name under images/ and the flight column value.

assert os.path.exists(f"{BASE}/frame_status.csv"), \
    "clean_data installation missing - this tool only ingests into it"
assert os.path.isdir(SRC), f"source folder not found: {SRC}"
DST = f"{BASE}/images/{FLIGHT}"

def canon(name):
    m = re.match(r"(P\d+)", os.path.splitext(os.path.basename(name))[0])
    return m.group(1) if m else None

existing = {r["stem"] for r in csv.DictReader(open(f"{BASE}/frame_status.csv"))}
print(f"store currently holds {len(existing)} frames; ingesting '{FLIGHT}' "
      f"from {SRC}")

# %% ===== CELL 2: copy + canonicalize =======================================
src_files = sorted(glob.glob(f"{SRC}/*.JPG") + glob.glob(f"{SRC}/*.jpg"))
plan, refused, collide_new, collide_store = {}, [], [], []
for p in src_files:
    b = os.path.basename(p)
    if b.lower().startswith("annotated"): refused.append(p); continue
    st = canon(b)
    if st is None: refused.append(p); continue
    if st in plan and os.path.getsize(p) != os.path.getsize(plan[st]):
        collide_new.append(st); continue
    if st in existing:
        collide_store.append(st); continue
    plan.setdefault(st, p)
print(f"{len(src_files)} source files -> {len(plan)} unique new frames | "
      f"refused {len(refused)}")
assert not collide_new, f"same stem, different content in source: {collide_new[:5]}"
# A stem collision with the EXISTING store means the camera reused P-codes
# across flights. STOP and decide a renaming scheme together before
# ingesting - nothing has been copied yet.
assert not collide_store, (f"{len(collide_store)} stems already exist in the "
    f"store (camera numbering reuse): {collide_store[:8]} - do not proceed")

os.makedirs(DST, exist_ok=True)
n = 0
for st, p in sorted(plan.items()):
    d = f"{DST}/{st}.JPG"
    if os.path.exists(d): continue
    shutil.copy2(p, d); n += 1
    if n % 50 == 0: print(f"  copied {n} ...")
print(f"copied {n} ({len(plan)-n} already in place) -> images/{FLIGHT}/")

# %% ===== CELL 3: register in frame_status.csv ==============================
path = f"{BASE}/frame_status.csv"
shutil.copy2(path, path.replace(".csv",
             f".bak-{time.strftime('%Y%m%d-%H%M')}.csv"))
have = {r["stem"] for r in csv.DictReader(open(path))}
new_rows = [[st, FLIGHT, "unreviewed", "-", time.strftime("%Y-%m-%d")]
            for st in sorted(plan) if st not in have]
with open(path, "a", newline="") as f:
    csv.writer(f).writerows(new_rows)
print(f"registered {len(new_rows)} frames as unreviewed under '{FLIGHT}'")

# %% ===== CELL 4: altitude audit (Parrot AnafiUSA XMP) ======================
# The instrument is calibrated for the ~13.7 m / 4.66 mm-per-px regime.
# Frames flown far outside it (ascent/descent) have differently-sized
# animals and were EXCLUDED in survey 1 (e.g. P0380046 at 4.5 m). This
# cell reads AboveGroundAltitude from the Parrot XMP and flags outliers;
# the decision to exclude stays with you, recorded in the run notes.
import re as _re
AGL_OK = (11.0, 16.0)       # metres; flag outside this band

def read_agl(path):
    with open(path, "rb") as f:
        head = f.read(262144)
    m = _re.search(rb"AboveGroundAltitude>([-0-9]+)/([0-9]+)<", head)
    if not m: return None
    num, den = int(m.group(1)), int(m.group(2))
    return num / den if den else None

flags, missing = [], 0
for st in sorted(plan):
    agl = read_agl(f"{DST}/{st}.JPG")
    if agl is None: missing += 1; continue
    if not (AGL_OK[0] <= agl <= AGL_OK[1]):
        flags.append((st, round(agl, 2)))
print(f"altitude audit: {len(plan)-missing} frames with AGL, "
      f"{missing} without (non-Parrot or stripped XMP)")
if flags:
    print(f"OUTSIDE {AGL_OK} m - review before scoring, likely exclude:")
    for st, a in flags: print(f"  {st}: {a} m")
else:
    print(f"all frames within {AGL_OK} m - nothing to exclude")

# %% ===== CELL 5: summary ===================================================
tab = list(csv.DictReader(open(f"{BASE}/frame_status.csv")))
store = {os.path.splitext(os.path.basename(p))[0]
         for p in glob.glob(f"{BASE}/images/*/*.JPG")}
assert store == {r["stem"] for r in tab}, "store/table mismatch!"
print(f"store: {len(store)} frames | flights: "
      f"{dict(Counter(r['flight'] for r in tab))}")
print(f"\n'{FLIGHT}' is installed. Next steps:")
print(f"  1. score it: N6 apply section with FLIGHT = '{FLIGHT}'")
print(f"  2. review every frame in the app (images -> images/{FLIGHT}, "
      f"detections -> the run's frames folder)")
print(f"  3. verdicts update frame_status (unreviewed -> turtle/empty, "
      f"provenance assisted) and confirmed animals append to the ledger")
print(f"  4. the count = verified detections at the frozen T; never "
      f"retrain mid-comparison")
