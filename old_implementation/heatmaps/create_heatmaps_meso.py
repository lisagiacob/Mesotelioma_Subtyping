import os
import argparse
from pathlib import Path

import h5py
import yaml
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn.functional as F

import openslide
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model_clam import CLAM_MB

def load_yaml(path: str | Path) -> dict:
    path = Path(path)
    with path.open("r") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path):
    Path(path).mkdir(parents=True, exist_ok=True)


def set_seeds(seed: int = 1):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Caricamento features (.h5) + coords (.csv)
def load_features_and_coords_from_h5_and_csv(
    slide_id: str,
    data_args: dict,
    feature_key: str = "features",
) -> tuple[torch.Tensor, np.ndarray]:
    """
    Carica:
      - features patch-level da uno .h5
      - coordinate X,Y da un .csv

    Assunzioni:
      - file features: <h5_dir>/<slide_id>.h5  con dataset feature_key (N,D)
      - file coords:   <coord_csv_dir>/<slide_id>.csv
      - righe del csv sono nello stesso ordine delle feature
      - colonne del csv: X, Y (o X_coord,Y_coord se cambi qui sotto)
    """
    h5_dir = Path(data_args["h5_dir"])
    csv_dir = Path(data_args["coord_csv_dir"])

    h5_path = h5_dir / f"{slide_id}.h5"
    csv_path = csv_dir / f"{slide_id}.csv"

    if not h5_path.is_file():
        raise FileNotFoundError(f"File features .h5 non trovato: {h5_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"File coords .csv non trovato: {csv_path}")

    # ---- FEATURES dallo .h5 ----
    with h5py.File(h5_path, "r") as f:
        if feature_key not in f:
            raise RuntimeError(
                f"Nello .h5 {h5_path} non trovo dataset '{feature_key}'. "
                f"Dataset presenti: {list(f.keys())}"
            )
        feats = f[feature_key][:]

    features = torch.from_numpy(feats).float()

    # ---- COORDS dal .csv ----
    df = pd.read_csv(csv_path)

    cand_x = ["X", "x", "x_coord", "X_coord"]
    cand_y = ["Y", "y", "y_coord", "Y_coord"]

    col_x = next((c for c in cand_x if c in df.columns), None)
    col_y = next((c for c in cand_y if c in df.columns), None)

    if col_x is None or col_y is None:
        raise RuntimeError(
            f"Non trovo colonne X/Y nel csv {csv_path}. "
            f"Colonne trovate: {list(df.columns)}"
        )

    coords = df[[col_x, col_y]].to_numpy(dtype=np.int32)

    if coords.shape[0] != features.shape[0]:
        raise RuntimeError(
            f"Mismatch features/coords per {slide_id}: "
            f"{features.shape[0]} features vs {coords.shape[0]} coords dal csv."
        )

    return features, coords


class WSIWrapper:
    def __init__(self, slide_path: Path):
        self.slide_path = slide_path
        self.wsi = openslide.OpenSlide(str(slide_path))
        self.w0, self.h0 = self.wsi.dimensions

    def get_thumbnail(self, max_size: int = 4096) -> Image.Image:
        if self.w0 >= self.h0:
            new_w = max_size
            new_h = int(max_size * self.h0 / self.w0)
        else:
            new_h = max_size
            new_w = int(max_size * self.w0 / self.h0)
        thumb = self.wsi.get_thumbnail((new_w, new_h)).convert("RGB")
        return thumb

    def read_patch(self, x: int, y: int, patch_size: int) -> Image.Image:
        """
        Ritaglia una patch (livello 0) e la converte in RGB.
        """
        img = self.wsi.read_region((int(x), int(y)), level=0,
                                   size=(patch_size, patch_size)).convert("RGB")
        return img


def initialize_wsi(slide_id: str, data_args: dict) -> WSIWrapper:
    slide_dir = Path(data_args["slide_dir"])
    slide_ext = data_args.get("slide_ext", ".ndpi")
    slide_path = slide_dir / f"{slide_id}{slide_ext}"
    if not slide_path.is_file():
        raise FileNotFoundError(f"WSI non trovato: {slide_path}")
    return WSIWrapper(slide_path)

def build_model_from_ckpt(model_args: dict, device: torch.device) -> CLAM_MB:
    ckpt_path = Path(model_args["ckpt_path"])
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint non trovato: {ckpt_path}")

    n_classes = 3
    embed_dim = int(model_args["embed_dim"])
    drop_out = float(model_args.get("drop_out", 0.25))
    k_sample = int(model_args.get("k_sample", 8))
    model_size = model_args.get("model_size", "small")

    model = CLAM_MB(
        gate=True,
        size_arg=model_size,
        dropout=drop_out,
        k_sample=k_sample,
        n_classes=n_classes,
        subtyping=True,
        embed_dim=embed_dim,
        instance_loss_fn=None,
    ).to(device)

    # load checkpoint
    raw_state = torch.load(ckpt_path, map_location=device)
    if isinstance(raw_state, dict) and "state_dict" in raw_state:
        state_dict = raw_state["state_dict"]
    else:
        state_dict = raw_state

    # filter out instance_loss_fn
    filtered_state_dict = {
        k: v for k, v in state_dict.items()
        if not k.startswith("instance_loss_fn.")
    }
    missing, unexpected = model.load_state_dict(filtered_state_dict, strict=False)

    if missing:
        print(f"[build_model_from_ckpt] WARNING: missing keys: {missing}")
    if unexpected:
        print(f"[build_model_from_ckpt] WARNING: unexpected keys: {unexpected}")

    model.eval()
    return model



@torch.inference_mode()
def infer_single_slide_mesothelioma(
    model: CLAM_MB,
    features: torch.Tensor,
    true_label_int: int | None,
    n_classes: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, int]:
    X = features.to(device)

    labels = None
    if true_label_int is not None:
        labels = torch.tensor([true_label_int], device=device)

    logits, Y_prob, Y_hat, A_raw, instance_dict = model(
        X, label=labels, instance_eval=True, return_features=False
    )

    probs = Y_prob.squeeze(0).detach().cpu().numpy()
    pred_class = int(np.argmax(probs))

    A_np = A_raw.detach().cpu().numpy()

    if A_np.ndim == 2:
        if A_np.shape[0] == n_classes:
            class_idx = pred_class if true_label_int is None else int(true_label_int)
            A_slide = A_np[class_idx]
        else:
            A_slide = A_np[0]
    elif A_np.ndim == 1:
        A_slide = A_np
    else:
        raise RuntimeError(f"Forma inattesa di A_raw: {A_np.shape}")

    return A_slide.astype(np.float32), probs.astype(np.float32), pred_class


# Heatmap drawing
def normalize_scores_to_percentiles(scores: np.ndarray) -> np.ndarray:
    # Converte gli score di attenzione in [0,1] via ranking (percentili).
    scores = scores.astype(np.float64)
    N = len(scores)
    if N <= 1:
        return np.zeros_like(scores, dtype=np.float32)
    order = np.argsort(scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(N)
    percentiles = ranks / (N - 1)
    return percentiles.astype(np.float32)


def draw_heatmap_on_wsi(
    slide_id: str,
    wsi: WSIWrapper,
    coords: np.ndarray,      # (N, 2)
    scores: np.ndarray,      # (N,) attenzioni normalizzate [0,1]
    patch_size: int,
    save_path: Path,
    alpha: float = 0.5,
):
    #Costruisce una heatmap 2D a bassa risoluzione, la colora e la sovrappone alla thumbnail WSI.
    thumb = wsi.get_thumbnail(max_size=4096)
    thumb_w, thumb_h = thumb.size
    w0, h0 = wsi.w0, wsi.h0

    scale_x = thumb_w / w0
    scale_y = thumb_h / h0

    score_map = np.zeros((thumb_h, thumb_w), dtype=np.float32)

    N = coords.shape[0]
    for i in range(N):
        x0_level0, y0_level0 = coords[i]
        s = float(scores[i])

        x0 = int(x0_level0 * scale_x)
        y0 = int(y0_level0 * scale_y)
        pw = int(patch_size * scale_x)
        ph = int(patch_size * scale_y)

        x1 = min(thumb_w, x0 + pw)
        y1 = min(thumb_h, y0 + ph)

        if x0 >= thumb_w or y0 >= thumb_h:
            continue

        # usa max per gestire overlap
        current = score_map[y0:y1, x0:x1]
        if current.size == 0:
            continue
        score_map[y0:y1, x0:x1] = np.maximum(current, s)

    if score_map.max() > 0:
        score_map /= score_map.max()

    cmap = plt.get_cmap("jet")
    heat_rgba = cmap(score_map)
    heat_rgb = (heat_rgba[..., :3] * 255).astype(np.uint8)

    heat_img = Image.fromarray(heat_rgb)
    thumb_arr = np.array(thumb, dtype=np.uint8)

    alpha = float(alpha)
    blended = (alpha * heat_rgb + (1.0 - alpha) * thumb_arr).astype(np.uint8)
    blended_img = Image.fromarray(blended)

    ensure_dir(save_path.parent)
    blended_img.save(save_path)


def save_topk_patches(
    slide_id: str,
    class_name: str,
    wsi: WSIWrapper,
    coords: np.ndarray,
    scores: np.ndarray,
    patch_size: int,
    out_dir: Path,
    k: int,
):
    ensure_dir(out_dir)
    N = len(scores)
    k = min(k, N)
    if k <= 0:
        return

    idx_sorted = np.argsort(-scores)
    top_idx = idx_sorted[:k]

    for rank, i in enumerate(top_idx, start=1):
        x, y = coords[i]
        patch_img = wsi.read_patch(int(x), int(y), patch_size)
        fname = f"{slide_id}_cls-{class_name}_top{rank:02d}.png"
        patch_img.save(out_dir / fname)

def main():
    parser = argparse.ArgumentParser(description="CLAM heatmaps per mesotelioma (E/B/S) da features .h5 + coords .csv")
    parser.add_argument("--config", required=True, help="YAML di config (es. heatmaps/configs/meso_config.yaml)")
    parser.add_argument("--feature_key", default="features", help="chiave dataset dentro l'h5 (default: features)")
    parser.add_argument("--cpu", action="store_true", help="forza CPU")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    exp_args = cfg["exp_arguments"]
    data_args = cfg["data_arguments"]
    model_args = cfg["model_arguments"]
    sample_args = cfg.get("sample_arguments", {})

    n_classes = int(exp_args["n_classes"])
    class_names = exp_args.get("class_names", [str(i) for i in range(n_classes)])
    assert len(class_names) == n_classes

    raw_save_root = Path(exp_args["raw_save_dir"]) / exp_args["save_exp_code"]
    prod_save_root = Path(exp_args["production_save_dir"]) / exp_args["save_exp_code"]
    ensure_dir(raw_save_root)
    ensure_dir(prod_save_root)

    alpha = float(exp_args.get("alpha", 0.5))

    patch_size = int(data_args["patch_size"])
    process_list_path = Path(data_args["process_list"])
    label_dict = data_args.get("label_dict", None)

    k_top = int(sample_args.get("k_top", 15))
    seed = int(sample_args.get("seed", 1))
    set_seeds(seed)

    device = torch.device("cpu" if not torch.cuda.is_available() else "cuda")
    print(f"Using device: {device}")

    model = build_model_from_ckpt(model_args, device)

    # process_list: slide_id,label
    df_proc = pd.read_csv(process_list_path)
    if "slide_id" not in df_proc.columns or "label" not in df_proc.columns:
        raise RuntimeError(f"process_list CSV deve avere colonne 'slide_id' e 'label': {process_list_path}")

    for idx_row, row in tqdm(df_proc.iterrows(), total=len(df_proc), desc="Slides"):
        slide_id = str(row["slide_id"])
        label_str = str(row["label"])

        true_label_int = None
        if label_dict is not None:
            true_label_int = int(label_dict[label_str])

        print(f"\n=== Slide {slide_id} (label={label_str}, true_label_int={true_label_int}) ===")

        # 1) WSI
        wsi = initialize_wsi(slide_id, data_args)

        # 2) features + coords
        feats, coords = load_features_and_coords_from_h5_and_csv(
            slide_id, data_args, feature_key=args.feature_key
        )  # feats: (N,D), coords: (N,2)

        # ave .npz raw (facoltativo)
        raw_npz_path = raw_save_root / f"{slide_id}_raw_features_coords.npz"
        np.savez_compressed(
            raw_npz_path,
            features=feats.numpy(),
            coords=coords,
            label=true_label_int,
        )

        # 3) CLAM
        A_slide, probs, pred_class = infer_single_slide_mesothelioma(
            model=model,
            features=feats,
            true_label_int=true_label_int,
            n_classes=n_classes,
            device=device,
        )

        pred_class_name = class_names[pred_class]
        print(f"Pred: {pred_class} ({pred_class_name}), probs={probs}")

        # 4) normalize scores -> percentiles
        scores = normalize_scores_to_percentiles(A_slide)

        # 5) heatmap
        hm_name = f"{slide_id}_cls-{pred_class_name}_heatmap.png"
        hm_path = prod_save_root / hm_name

        draw_heatmap_on_wsi(
            slide_id=slide_id,
            wsi=wsi,
            coords=coords,
            scores=scores,
            patch_size=patch_size,
            save_path=hm_path,
            alpha=alpha,
        )
        print(f"Heatmap salvata in: {hm_path}")

        # 6) top-k patch
        top_dir = prod_save_root / "top_patches" / slide_id
        save_topk_patches(
            slide_id=slide_id,
            class_name=pred_class_name,
            wsi=wsi,
            coords=coords,
            scores=scores,
            patch_size=patch_size,
            out_dir=top_dir,
            k=k_top,
        )
        print(f"Top-{k_top} patch salvati in: {top_dir}")


if __name__ == "__main__":
    main()
