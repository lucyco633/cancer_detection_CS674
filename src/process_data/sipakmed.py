import os
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "sipakmed"
KAGGLE_SLUG = "prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed"

CLASSES = ["dyskeratotic", "koilocytotic", "metaplastic", "parabasal", "superficial_intermediate"]
CLASS_KEYS = {
    "superficial": "superficial_intermediate",
    "parabasal": "parabasal",
    "koilo": "koilocytotic",
    "dysker": "dyskeratotic",
    "metaplas": "metaplastic",
}


def get_root() -> Path:
    """Dataset root. Uses $SIPAKMED_ROOT if set; otherwise kagglehub (cached after first download)."""
    env = os.environ.get("SIPAKMED_ROOT")
    if env:
        return Path(env)
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_SLUG))


def _find_class(rel_path: Path):
    s = str(rel_path).lower()
    for key, name in CLASS_KEYS.items():
        if key in s:
            return name
    return None


def build_index(root: Path | None = None, force: bool = False) -> pd.DataFrame:
    """Index of the cropped single-cell images. Paths are stored relative to the dataset root."""
    index_path = DATA_DIR / "index.csv"
    if index_path.exists() and not force:
        return pd.read_csv(index_path)

    root = root or get_root()
    rows = []
    for p in root.rglob("*"):
        if p.suffix.lower() not in {".bmp", ".png", ".jpg", ".jpeg"}:
            continue
        rel = p.relative_to(root)
        if "cropped" not in str(rel).lower():
            continue
        cls = _find_class(rel)
        if cls is None:
            continue
        m = re.match(r"(.+?)_(\d+)$", p.stem)
        cluster_id = m.group(1) if m else p.stem
        rows.append({
            "relpath": rel.as_posix(),
            "label": cls,
            "y": CLASSES.index(cls),
            "source_image": f"{cls}:{cluster_id}",
        })

    df = pd.DataFrame(rows).sort_values("relpath").reset_index(drop=True)
    assert len(df) == 4049, f"Expected 4049 cropped images, found {len(df)}"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(index_path, index=False)
    return df


def make_splits(seed: int = 0, force: bool = False):
    """Grouped, class-stratified train/val/test split (about 60/20/20) by source image."""
    paths = {n: DATA_DIR / f"{n}_seed{seed}.csv" for n in ("train", "val", "test")}
    if all(p.exists() for p in paths.values()) and not force:
        return tuple(pd.read_csv(paths[n]) for n in ("train", "val", "test"))

    df = build_index()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tv_idx, te_idx = next(sgkf.split(df, df["y"], groups=df["source_image"]))
    tv, test = df.iloc[tv_idx], df.iloc[te_idx]

    sgkf2 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgkf2.split(tv, tv["y"], groups=tv["source_image"]))
    train, val = tv.iloc[tr_idx], tv.iloc[va_idx]

    assert not set(train.source_image) & set(test.source_image)
    assert not set(val.source_image) & set(test.source_image)
    assert not set(train.source_image) & set(val.source_image)

    for name, d in (("train", train), ("val", val), ("test", test)):
        d.to_csv(paths[name], index=False)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


class SIPaKMeD(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None, root: Path | None = None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.root = root or get_root()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(self.root / row["relpath"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["y"])