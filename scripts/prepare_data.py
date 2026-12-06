import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from sipakmed import build_index, make_splits

df = build_index()
print(len(df), "images,", df["source_image"].nunique(), "source images")
print(df["label"].value_counts())

for seed in range(5):
    tr, va, te = make_splits(seed)
    print(f"seed {seed}: train={len(tr)} val={len(va)} test={len(te)}")