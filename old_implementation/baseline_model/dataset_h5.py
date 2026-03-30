# dataset h5
import re
from pathlib import Path
import h5py
import torch
from torch.utils.data import Dataset

LETTER_MAP = {"E": 0, "B": 1, "S": 2}
NAME_RE = re.compile(r"^M-(\d+)-([EBS])_resnet50_l3\.h5$", re.IGNORECASE)

def parse_label_from_name(path: str) -> int:
    stem = Path(path).name
    m = NAME_RE.match(stem)
    if not m:
        raise ValueError(f"Filename non conforme: {stem} (atteso M-XX-[E|B|S]_resnet50_l3.h5)")
    letter = m.group(2).upper()
    return LETTER_MAP[letter]

def parse_patient_from_name(path: str) -> str:
    # opzionale, se volessi fare split per-paziente: ritorna "XX"
    stem = Path(path).name
    m = NAME_RE.match(stem)
    return m.group(1) if m else stem

class H5BagsDataset(Dataset):
    """
    Ogni item = (feats[N,D] float32 torch.Tensor, label:int, meta:dict)
    - legge dataset 'features' dentro l'HDF5
    - non usa coords: per heatmap lo aggiungerai più avanti
    """
    def __init__(self, h5_dir: str | Path, feature_key: str = "features"):
        self.h5_dir = Path(h5_dir)
        self.feature_key = feature_key
        self.paths = sorted([str(p) for p in self.h5_dir.glob("*.h5")])
        if len(self.paths) == 0:
            raise RuntimeError(f"Nessun .h5 trovato in {self.h5_dir}")
        self.labels = [parse_label_from_name(p) for p in self.paths]
        self.slide_ids = [Path(p).stem for p in self.paths]
        self.patients = [parse_patient_from_name(p) for p in self.paths]

    def __len__(self): 
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        with h5py.File(p, "r") as f:
            X = f[self.feature_key][:]  # (N, D)
        feats = torch.from_numpy(X).float()
        y = int(self.labels[idx])
        meta = {"slide_id": self.slide_ids[idx], "path": p}
        return feats, y, meta
