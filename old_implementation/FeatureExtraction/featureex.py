from typing import Union, Optional
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

import numpy as np
import h5py
from torch.utils.data import DataLoader

# uso il mio dataloader
from FeatureExtraction.patch_dataset import (
    build_patch_dataloader,
    HistologyPatchDataset,
    CLASS2IDX,
)

# Funzione di trasformazione da applicare a ogni patch del WSI PRIMA di passarle alla rete neurale
# Riceve una immagine PIL (HxWx3 con valori 0-255) e restituisce un tensore normalizzato (3xHxW con valori float32 normalizzati tra -2 e 2)
patch_tf = transforms.Compose([
    transforms.ToTensor(),  # normalizzazione [0,1]
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]), # mean e std sono le statistiche di ImageNet
			 #Resnet richiede input normalizzati in questo modo
			 #normalizzo e tipicamente i valori soni tra -2 e 2
])

#Funzione principale che costruisce l'estrattore di feature basato su ResNet50 fino a layer3
#Entra un tensore di dimensione [B, 3, H, W] e esce un tensore di dimensione [B, 1024] (un vettore per patch)
def build_resnet50_layer3_extractor():
    #Istanzio ResNet-50 da torchvision.models con pesi pre-addestrati su ImageNet - v2: migliorati 
    backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    backbone.eval() #Modalità eval perché non serve il dropout o batchnorm in training
    for p in backbone.parameters():
        p.requires_grad = False  # 2) Freezing dei pesi

    # Riassemblo solo fino a layer3
    # ResNet: conv1 -> bn1 -> relu -> maxpool -> layer1 -> layer2 -> layer3 -> avgpool -> fc
    feature_stem = nn.Sequential(
        #Ricreo manualmente la sottorete fino a layer3
        #ogni nome (conv1, bn1, layer1, …) è un attributo del modello ResNet-50, con sequential li concateno
        backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
        backbone.layer1, backbone.layer2, backbone.layer3,
    )
    
    # Poi un Global Average Pool per comprimere HxW -> 1x1 e un Flatten
    #rende il vettore a dimensione fissa (1024) anche se le patch non sono tutte identiche in H×W 
    gap = nn.AdaptiveAvgPool2d((1,1)) # GAP per canale: comprimo HxW in 1x1
    flatten = nn.Flatten()

    # 5) Wrapper finale che restituisce un 1024-D
    model = nn.Sequential(feature_stem, gap, flatten)  # output: [B, 1024]
    return model

# ------------------------------------------------------------
# Utility: conta quante patch ha ogni slide per pre-allocare l'HDF5
# ------------------------------------------------------------

def count_patches_per_slide(ds: HistologyPatchDataset):
    """Ritorna due dizionari:
    - counts[slide_id] = numero di patch
    - labels[slide_id] = label indice associata alla slide
    Richiede che `ds.samples` contenga triple (path, label_idx, slide_id).
    """
    counts: dict[str, int] = {}
    labels: dict[str, int] = {}
    if not hasattr(ds, "samples"):
        raise AttributeError(
            "HistologyPatchDataset deve esporre ds.samples con (path, label, slide_id) per il pre-conteggio."
        )
    for path, y, slide_id in ds.samples:
        counts[slide_id] = counts.get(slide_id, 0) + 1
        if slide_id not in labels:
            labels[slide_id] = int(y)
    return counts, labels

# ------------------------------------------------------------
# Estrazione in batch e salvataggio per slide in HDF5
# ------------------------------------------------------------

def extract_per_slide(
    root_dir: Union[str, Path],
    out_dir: Union[str, Path],
    batch_size: int = 256,
    num_workers: int = 4,
    device:Optional[ str ] = None,
    pin_memory: bool = True,
):
    """
    Estrae feature 1024-D (ResNet50 tagliata a layer3) per tutte le patch sotto `root_dir`.
    Salva un file HDF5 per *ogni slide* dentro `out_dir` contenente:
      - dataset "features": shape [num_patches_slide, 1024] float32
      - dataset "names"   : shape [num_patches_slide] (string)
      - attrs: slide_id, label_idx, label_name

    Requisiti del tuo DataLoader (build_patch_dataloader):
      batch -> (xb, yb, sids, paths)
        xb    : Tensor [B,3,H,W] già normalizzato (ImageNet)
        yb    : LongTensor (etichette, non usato nello smistamento)
        sids  : lista/array di slide_id (len=B)
        paths : lista/array di path/nome patch (len=B)
    """
    import time
    import os
    t0 = time.time()
    print(f"[INFO] PID: {os.getpid()}", flush=True)
    print(f"[INFO] Inizio estrazione feature")
    print(f"       Root dir : {root_dir}")
    print(f"       Out dir  : {out_dir}")
    print(f"       Batch    : {batch_size}")
    print(f"       Workers  : {num_workers}")
    print(f"       Device   : {device}")

    device = device or ("cuda" if torch.cuda.is_available() else "cpu") 
    
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Dataset solo per pre-conteggio; NON riapplichiamo transform se già nel tuo Dataset
    ds = HistologyPatchDataset(root_dir)
    counts, slide_label = count_patches_per_slide(ds)
    total_patches = sum(counts.values())
    print(f"[INFO] Trovate {len(counts)} slide e {total_patches} patch totali.")
    
    # DataLoader reale per l'estrazione
    dl = build_patch_dataloader(
        root_dir=root_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(pin_memory and device == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    print(f"[INFO] DataLoader creato correttamente con {len(dl)} batch previsti.")
    

    # Modello estrattore
    model = build_resnet50_layer3_extractor().to(device).eval()
    feat_dim = 1024

    # Prepara un HDF5 per ogni slide con dataset pre-allocati
    h5_map: dict[str, h5py.File] = {}
    write_idx: dict[str, int] = {}
    inv_map = {v: k for k, v in CLASS2IDX.items()} if 'CLASS2IDX' in globals() else None

    for sid, n in counts.items():
        h5_path = out_dir / f"{sid}_resnet50_l3.h5"
        f = h5py.File(h5_path, "w")
        f.create_dataset("features", shape=(n, feat_dim), dtype="float32")
        f.create_dataset("names",    shape=(n,), dtype=h5py.string_dtype())
        # Metadati
        f.attrs["slide_id"] = sid
        f.attrs["label_idx"] = int(slide_label[sid])
        if inv_map is not None:
            f.attrs["label_name"] = inv_map.get(int(slide_label[sid]), "")
        h5_map[sid] = f
        write_idx[sid] = 0

    use_amp = (device == "cuda")
    try:
        with torch.no_grad():
            print(f"[INFO] Inizio loop batch...")
            for batch in dl:
                # batch atteso: (xb, yb, sids, paths)
                if len(batch) == 4:
                    xb, yb, sids, paths = batch
                else:
                    raise RuntimeError(
                        "Il tuo DataLoader deve restituire (xb, yb, sids, paths). Aggiorna build_patch_dataloader."
                    )

                xb = xb.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    feats = model(xb).float().cpu().numpy()  # [B,1024]

                processed = sum(write_idx.values())
                total = sum(counts.values())
                print(f"[PROGRESS] Patch processate: {processed}/{total} ({processed/total*100:.1f}%)", flush=True)

                # Smista per slide
                for i in range(feats.shape[0]):
                    sid = str(sids[i])
                    f = h5_map[sid]
                    j = write_idx[sid]
                    f["features"][j] = feats[i]
                    f["names"][j] = str(paths[i])
                    write_idx[sid] = j + 1
    finally:
        # Chiudi tutti i file HDF5 anche in caso di errore
        for f in h5_map.values():
            try:
                f.close()
            except Exception:
                pass

    # Verifica finale: tutte le patch previste sono state scritte
    for sid, n in counts.items():
        if write_idx[sid] != n:
            raise RuntimeError(f"Write count mismatch per slide {sid}: scritto {write_idx[sid]} su {n}")

    print(f"[INFO] Estrazione completata in {time.time()-t0:.1f} secondi")
    print(f"✔ Salvati {len(h5_map)} file HDF5 in {out_dir}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Root del dataset patch: <root>/<class>/<slide_id>/*.png")
    parser.add_argument("--out_dir", required=True, help="Cartella di output per i file .h5")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cpu", action="store_true", help="Forza l'esecuzione su CPU")
    args = parser.parse_args()

    device = "cpu" if args.cpu else None
    extract_per_slide(
        root_dir=args.root,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )