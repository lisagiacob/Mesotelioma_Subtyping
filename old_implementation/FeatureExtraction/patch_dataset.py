# FeatureExtraction/patch_dataset.py
import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Union, Optional, Union
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# --- Dataset configuration ---
ALLOWED_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
MASK_TOKENS = ("mask", "_m", "-mask")  # substrings that indicate a mask file


def _is_mask(path: Path) -> bool:
    name = path.name.lower()
    # ignore files in directories named 'mask'/'masks' as well
    if any(part.lower() in {"mask", "masks"} for part in path.parts):
        return True
    return any(tok in name for tok in MASK_TOKENS)


def _is_patch_image(path: Path) -> bool:
    return (path.suffix.lower() in ALLOWED_EXTS) and (not _is_mask(path))


# Funzione di trasformazione da applicare a ogni patch del WSI PRIMA di passarle alla rete neurale
# Riceve una immagine PIL (HxWx3 con valori 0-255) e restituisce un tensore normalizzato (3xHxW con valori float32 normalizzati tra -2 e 2)
patch_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

CLASS2IDX = {"epithelioid": 0, "sarcomatoid": 1, "biphasic": 2}

class HistologyPatchDataset(Dataset):
    """
    Scansiona dataset/<class>/<slide_id>/*.png e restituisce patch singole:
    __getitem__ -> (tensor[3,H,W], label:int, slide_id:str, patch_path:str)
    """
    def __init__(self, root_dir: Union[str, Path],
                 transform = patch_tf,
                 classes: Optional[List[str]] = None):
        self.root = Path(root_dir)
        self.transform = transform
        self.samples: List[Tuple[Path, int, str]] = []  # (patch_path, label_idx, slide_id)

        if classes is None:
            classes = [d.name for d in self.root.iterdir() if d.is_dir()]
            classes = sorted([c for c in classes if c in CLASS2IDX])
        for cls in classes:
            cls_dir = self.root / cls
            if not cls_dir.is_dir():
                continue
            # deterministic order of slides
            slide_dirs = sorted([d for d in cls_dir.iterdir() if d.is_dir()], key=lambda p: p.name)
            for slide_dir in slide_dirs:
                slide_id = slide_dir.name
                # collect images matching allowed extensions, excluding masks, deterministic order
                img_paths = []
                for ext in ALLOWED_EXTS:
                    img_paths.extend(slide_dir.glob(f"*{ext}"))
                img_paths = sorted([p for p in img_paths if _is_patch_image(p)], key=lambda p: p.name)
                for img_path in img_paths:
                    self.samples.append((img_path, CLASS2IDX[cls], slide_id))

        # Optional: verbose summary if PATCH_DS_VERBOSE is set
        if os.environ.get("PATCH_DS_VERBOSE", "0") == "1":
            from collections import Counter
            c = Counter([s[2] for s in self.samples])
            total = len(self.samples)
            print(f"[HistologyPatchDataset] Trovate {total} patch in {len(c)} slide.")
            for sid, n in sorted(c.items()):
                print(f"  - {sid}: {n} patch")

        if len(self.samples) == 0:
            raise RuntimeError(f"Nessuna patch trovata in {self.root}. Controlla struttura/dati.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, y, slide_id = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        x = self.transform(img) if self.transform is not None else transforms.ToTensor()(img)
        return x, y, slide_id, str(img_path)

    def save_index_csv(self, out_csv: Union[str, Path]):
        """Esporta una tabella che mappa l'indice (riga nel dump) -> (patch_path, slide_id, label_idx).
        Utile per tracciare quale patch corrisponde a ciascuna riga delle feature.
        """
        import csv
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row_idx", "patch_path", "slide_id", "label_idx"])  # header
            for i, (p, y, sid) in enumerate(self.samples):
                w.writerow([i, str(p), sid, y])


def build_patch_dataloader(root_dir: Union[str, Path],
                           batch_size: int = 128,
                           num_workers: int = 4,
                           pin_memory: bool = True,
                           persistent_workers: bool = True) -> DataLoader:
    ds = HistologyPatchDataset(root_dir)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,                # tipicamente OFF in fase di feature dump
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        drop_last=False,
    )

if __name__ == "__main__":
    # test locale veloce
    dl = build_patch_dataloader("dataset", batch_size=4, num_workers=0)
    for x, y, sid, path in dl:
        print(x.shape, y, sid, path)
        break
    # ds = dl.dataset
    # ds.save_index_csv("/tmp/patch_index.csv")