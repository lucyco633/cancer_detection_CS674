import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load credentials from .env if it exists (does nothing if the file is missing)
load_dotenv(PROJECT_ROOT / ".env")

# Optional: keep the data inside your project instead of the default ~/.cache folder.
# Uncomment BEFORE importing kagglehub.
# os.environ["KAGGLEHUB_CACHE"] = str(PROJECT_ROOT / "data" / "kaggle_cache")

import kagglehub

SLUG = "prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed"

# Warn early if no credentials are visible
has_env = "KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ
has_file = (Path.home() / ".kaggle" / "kaggle.json").exists()
if not (has_env or has_file):
    print("Warning: no Kaggle credentials found. Set KAGGLE_USERNAME and KAGGLE_KEY "
          "(for example in a .env file) or save kaggle.json to ~/.kaggle/.")

path = Path(kagglehub.dataset_download(SLUG))
print("Downloaded to:", path)

# Verify: expect 4049 cropped single-cell images across 5 class folders
crops = [p for p in path.rglob("*.bmp") if "cropped" in str(p).lower()]
print("Cropped images:", len(crops))

counts = {}
for p in crops:
    cls = p.relative_to(path).parts[0]
    counts[cls] = counts.get(cls, 0) + 1
print(counts)

assert len(crops) == 4049, "Unexpected count: the download may be incomplete or a different version."
print("OK")