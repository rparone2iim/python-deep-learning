"""Télécharge un sous-ensemble équilibré d'OpenFake (core) et le redimensionne en 144×144.

    uv run python download.py

Le dataset complet fait 3,4 To : on lit seulement quelques row groups (~70 images)
dans beaucoup de fichiers parquet différents, pour avoir un maximum de générateurs.
"""

import io
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image
from tqdm import tqdm

SEED = 1337
REPO = "datasets/ComplexDataLab/OpenFake@v2.0/core"
IMG_SIZE = 144
N_PER_CLASS = {"train": 4000, "test": 500}
N_FILES = {"train": 130, "test": 13}
ROW_GROUPS_PER_FILE = {"train": 1, "test": 2}
COLUMNS = ["image", "label", "model", "type", "release_date", "row_id"]

DATA_DIR = Path(__file__).resolve().parent / "data"
IMAGES_DIR = DATA_DIR / "images"

fs = HfFileSystem()
rng = random.Random(SEED)


def save_image(row, split):
    raw = row.pop("image")["bytes"]
    image = Image.open(io.BytesIO(raw))
    row.update(
        split_openfake=split,
        format=image.format,
        width=image.width,
        height=image.height,
        mode=image.mode,
        file_kb=len(raw) / 1000,
        file=f"images/{row['row_id']}.png",
    )
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.convert("RGB").resize(
        (IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS, box=(left, top, left + side, top + side), reducing_gap=3.0
    )
    image.save(DATA_DIR / row["file"])
    return row


def read_random_row_groups(path, split):
    with fs.open(path, block_size=32 * 2**20) as f:
        parquet = pq.ParquetFile(f)
        groups = random.Random(f"{SEED}-{path}").sample(range(parquet.num_row_groups), ROW_GROUPS_PER_FILE[split])
        rows = parquet.read_row_groups(groups, columns=COLUMNS).to_pylist()
    return [save_image(row, split) for row in rows]


def download(split):
    files = sorted(p for p in fs.ls(REPO, detail=False) if p.split("/")[-1].startswith(split))
    files = rng.sample(files, min(N_FILES[split], len(files)))

    rows = []
    with ProcessPoolExecutor(8) as pool:
        for chunk in tqdm(pool.map(read_random_row_groups, files, [split] * len(files)), total=len(files), desc=split):
            rows += chunk

    by_label = {label: [r for r in rows if r["label"] == label] for label in ("real", "fake")}
    kept = [r for group in by_label.values() for r in rng.sample(group, min(N_PER_CLASS[split], len(group)))]
    kept_files = {r["file"] for r in kept}
    for r in rows:
        if r["file"] not in kept_files:
            (DATA_DIR / r["file"]).unlink()
    return kept


if __name__ == "__main__":
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    metadata = pd.DataFrame(download("train") + download("test"))
    metadata.to_csv(DATA_DIR / "metadata.csv", index=False)
    print(metadata.groupby(["split_openfake", "label"]).size())
