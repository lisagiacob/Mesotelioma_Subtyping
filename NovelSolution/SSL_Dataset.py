from __future__ import annotations

from bisect import bisect_right
from pathlib import Path

import h5py
import openslide
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, get_worker_info

from NovelSolution.pipeline_utils import canonical_slide_id


class MesoCoordWSIDataset(Dataset):
    def __init__(
        self,
        h5_paths,
        wsi_root,
        wsi_ext=".ndpi",
        transform=None,
        return_coords=False,
        strict=True,
    ):
        self.h5_paths = [Path(path) for path in h5_paths]
        self.wsi_root = Path(wsi_root)
        self.wsi_ext = wsi_ext
        self.transform = transform
        self.return_coords = return_coords
        self.strict = strict
        self.file_meta = []
        self._cum_counts = []
        self._slide_cache = {}
        total = 0

        for path in self.h5_paths:
            if not path.exists():
                if strict:
                    raise FileNotFoundError(f"Patch file not found: {path}")
                continue

            with h5py.File(path, "r") as h5_file:
                if "coords" not in h5_file:
                    if strict:
                        raise KeyError(f"Missing 'coords' dataset in {path}")
                    continue

                coords = h5_file["coords"]
                if coords.shape[0] == 0:
                    continue
                coords_array = np.asarray(coords[:], dtype=np.int32)

                slide_id = canonical_slide_id(path.stem)
                wsi_path = self.wsi_root / f"{slide_id}{self.wsi_ext}"
                if not wsi_path.exists():
                    if strict:
                        raise FileNotFoundError(f"WSI file not found for {path}: {wsi_path}")
                    continue

                start_idx = total
                total += int(coords_array.shape[0])
                self._cum_counts.append(total)
                self.file_meta.append(
                    {
                        "h5_path": path,
                        "slide_id": slide_id,
                        "wsi_path": wsi_path,
                        "coords": coords_array,
                        "start_idx": start_idx,
                        "end_idx": total,
                        "patch_size": int(coords.attrs.get("patch_size", 256)),
                        "patch_level": int(coords.attrs.get("patch_level", 0)),
                    }
                )

        self._total_patches = total
        if self._total_patches == 0:
            raise RuntimeError("No patches found for the requested SSL dataset")

    def __len__(self):
        return self._total_patches

    def _cache_key(self, file_idx: int) -> tuple[int, int]:
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        return worker_id, file_idx

    def _get_slide(self, file_idx: int):
        key = self._cache_key(file_idx)
        if key not in self._slide_cache:
            self._slide_cache[key] = openslide.open_slide(str(self.file_meta[file_idx]["wsi_path"]))
        return self._slide_cache[key]

    def _load_patch(self, idx: int):
        file_idx = bisect_right(self._cum_counts, idx)
        prev_count = 0 if file_idx == 0 else self._cum_counts[file_idx - 1]
        local_idx = idx - prev_count

        meta = self.file_meta[file_idx]
        coord = meta["coords"][local_idx]
        slide = self._get_slide(file_idx)
        image = slide.read_region(
            (int(coord[0]), int(coord[1])),
            meta["patch_level"],
            (meta["patch_size"], meta["patch_size"]),
        ).convert("RGB")
        return image, coord

    def __getitem__(self, idx: int):
        image, coord = self._load_patch(idx)
        if self.transform is not None:
            image = self.transform(image)
        if self.return_coords:
            return {"img": image, "coord": coord}
        return image

    def slide_ranges(self) -> list[tuple[int, int]]:
        return [(meta["start_idx"], meta["end_idx"]) for meta in self.file_meta]

    def __del__(self):
        for slide in self._slide_cache.values():
            try:
                slide.close()
            except Exception:
                pass


class MesoCoordWSISSLDataset(MesoCoordWSIDataset):
    def __getitem__(self, idx: int):
        image, _ = self._load_patch(idx)
        if self.transform is None:
            return image
        return self.transform(image)


class SimCLRTransform:
    def __init__(self, base_transform):
        self.base_transform = base_transform

    def __call__(self, x: Image.Image):
        return self.base_transform(x), self.base_transform(x)
