"""
Preprocess SIPaKMeD crops for model training.

Pipeline per image: pad to a square (border-color fill, content centered)
-> resize to 224x224 (bicubic) -> save as lossless PNG.

Normalization is NOT baked in, because mean/std differ by model.
Apply it at load time with ProcessedSIPaKMeD(mean=..., std=...).

Run once from the project root:
    python src/preprocess.py
    python src/preprocess.py --force     # redo everything
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

from sipakmed import DATA_DIR, build_index, get_root

SIZE = 224
PROCESSED_DIR = DATA_DIR / "processed_224"

# Common values, quoted from memory. Prefer reading them from each model's
# processor (processor.image_mean / processor.image_std) or model card.
IMAGENET_MEAN_STD = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIP_MEAN_STD = ([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758])


# ---------- core preprocessing ----------

def border_fill_color(arr: np.ndarray) -> tuple:
    """Median color of the outermost pixel ring (a rough background estimate)."""
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    return tuple(int(v) for v in np.median(border, axis=0))


def pad_to_square(img: Image.Image) -> Image.Image:
    """Pad the shorter side so the image is square, keeping the content centered."""
    img = img.convert("RGB")
    w, h = img.size
    if w == h:
        return img
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), border_fill_color(np.asarray(img)))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def preprocess_image(img: Image.Image, size: int = SIZE) -> Image.Image:
    """Pad to square, then resize. PIL's bicubic resize antialiases when shrinking."""
    return pad_to_square(img).resize((size, size), Image.BICUBIC)


def processed_path(relpath: str, processed_dir: Path = PROCESSED_DIR) -> Path:
    return processed_dir / Path(relpath).with_suffix(".png")


# ---------- batch job ----------

def _process_one(args):
    src, dst, force = args
    with Image.open(src) as im:
        w, h = im.size
        if force or not dst.exists():
            out = preprocess_image(im)
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.save(dst, format="PNG")
    return w, h


def run(force: bool = False, workers: int = 4):
    df = build_index()
    root = get_root()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    tasks = [(root / r, processed_path(r), force) for r in df["relpath"]]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        sizes = list(ex.map(_process_one, tasks, chunksize=32))

    out = df.copy()
    out["orig_w"] = [s[0] for s in sizes]
    out["orig_h"] = [s[1] for s in sizes]
    out["scale"] = SIZE / out[["orig_w", "orig_h"]].max(axis=1)  # >1 = upsampled
    out["processed_relpath"] = [
        processed_path(r).relative_to(PROCESSED_DIR).as_posix() for r in df["relpath"]
    ]
    out.to_csv(DATA_DIR / "processed_index.csv", index=False)

    # Verify
    n_files = sum(1 for _ in PROCESSED_DIR.rglob("*.png"))
    assert n_files == len(df), f"Expected {len(df)} PNGs, found {n_files}"
    for rel in out["processed_relpath"].sample(20, random_state=0):
        with Image.open(PROCESSED_DIR / rel) as im:
            assert im.size == (SIZE, SIZE) and im.mode == "RGB", rel

    print(f"Processed {len(df)} images into {PROCESSED_DIR}")
    print(out.groupby("label")["scale"].describe().round(2))


# ---------- training-time dataset ----------

class ProcessedSIPaKMeD(Dataset):
    """
    Loads the preprocessed 224x224 PNGs.

    df:      a split DataFrame (from make_splits) with a 'relpath' column and 'y'.
    mean/std: use the values for the model you're feeding (see constants above).
    augment: flips and 90-degree rotations only (no padding artifacts). Use it for
             LoRA / fine-tuning on the train split; leave it off for embedding
             extraction and for val/test.
    """

    def __init__(self, df: pd.DataFrame, mean, std, augment: bool = False,
                 processed_dir: Path = PROCESSED_DIR):
        self.df = df.reset_index(drop=True)
        self.dir = Path(processed_dir)
        steps = []
        if augment:
            steps += [
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
            ]
        steps += [T.ToTensor(), T.Normalize(mean, std)]
        self.tf = T.Compose(steps)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(processed_path(row["relpath"], self.dir)) as im:
            x = self.tf(im.convert("RGB"))
        return x, int(row["y"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="reprocess existing files")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    run(force=args.force, workers=args.workers)