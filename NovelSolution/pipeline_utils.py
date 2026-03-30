from __future__ import annotations

import random
from pathlib import Path

import torch


LABEL_SUFFIXES = {"E", "B", "S"}


def canonical_slide_id(slide_id: str) -> str:
    slide_name = Path(str(slide_id)).stem
    parts = slide_name.split("-")
    if len(parts) >= 3 and parts[-1] in LABEL_SUFFIXES and parts[0].startswith("M"):
        return "-".join(parts[:-1])
    return slide_name


def resolve_patch_dir(data_h5_dir: str) -> Path:
    data_dir = Path(data_h5_dir)
    patch_dir = data_dir / "patches"
    return patch_dir if patch_dir.is_dir() else data_dir


def list_patch_h5_files(data_h5_dir: str) -> list[Path]:
    patch_dir = resolve_patch_dir(data_h5_dir)
    return sorted(patch_dir.glob("*.h5"))


def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def load_train_slide_ids(split_csv: str) -> set[str]:
    import pandas as pd

    split_path = Path(split_csv)
    df = pd.read_csv(split_path, dtype=str)
    split_cols = {"train", "val", "test"}
    if not split_cols.issubset(df.columns):
        raise ValueError(f"{split_csv} does not contain train/val/test columns")

    train_values = df["train"].dropna().astype(str).str.strip().str.lower()
    bool_like = len(train_values) > 0 and set(train_values.unique()).issubset({"0", "1", "true", "false"})

    if bool_like:
        id_columns = [col for col in df.columns if col not in split_cols]
        if not id_columns:
            raise ValueError(f"Could not find a slide-id column in boolean split file {split_csv}")
        id_col = id_columns[0]
        train_ids = df.loc[df["train"].map(_parse_bool), id_col].dropna().tolist()
    else:
        train_ids = df["train"].dropna().tolist()

    return {canonical_slide_id(slide_id) for slide_id in train_ids}


def build_train_h5_list(data_h5_dir: str, split_csv: str | None = None) -> list[Path]:
    h5_files = list_patch_h5_files(data_h5_dir)
    if split_csv is None:
        return h5_files

    allowed_ids = load_train_slide_ids(split_csv)
    return [path for path in h5_files if canonical_slide_id(path.stem) in allowed_ids]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def split_h5_files(
    h5_files: list[Path],
    val_fraction: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), got {val_fraction}")
    if len(h5_files) < 2 or val_fraction == 0.0:
        return list(h5_files), []

    shuffled = list(h5_files)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    val_count = max(1, int(round(len(shuffled) * val_fraction)))
    val_count = min(val_count, len(shuffled) - 1)
    val_files = sorted(shuffled[:val_count])
    train_files = sorted(shuffled[val_count:])
    return train_files, val_files
