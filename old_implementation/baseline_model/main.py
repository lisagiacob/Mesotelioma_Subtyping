# train main
import os, glob, argparse, random
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from topk.svm import SmoothTop1SVM
from torch.utils.data import DataLoader, Subset, Sampler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
)

from dataset_h5 import H5BagsDataset
from model_clam import CLAM_MB, CLAM_SB

# ---------- utils ----------
DEFAULT_CLASS_NAMES = ["E", "B", "S"]

def format_confusion_matrix(cm, class_names=DEFAULT_CLASS_NAMES, title="Confusion Matrix"):
    """
    cm: numpy array (C,C)
    class_names: list of str (len=C)
    Ritorna una stringa tabellare con intestazioni.
    """
    C = cm.shape[0]
    assert cm.shape == (C, C)
    assert len(class_names) == C

    # intestazioni
    header = ["true\\pred"] + list(class_names)

    # calcolo larghezze colonna
    col_widths = [max(len(header), 9)]  # per "true\pred"
    for j in range(C):
        col = [str(cm[i, j]) for i in range(C)]
        col_widths.append(max(len(class_names[j]), max(map(len, col))))

    # riga titolo
    lines = [title]

    # riga header
    header_row = "  ".join(h.ljust(col_widths[i]) for i, h in enumerate(header))
    lines.append(header_row)

    # separatore
    lines.append("-" * len(header_row))

    # righe dati
    for i in range(C):
        row_vals = [str(cm[i, j]) for j in range(C)]
        row = [class_names[i].ljust(col_widths[0])] + [row_vals[j].rjust(col_widths[j+1]) for j in range(C)]
        lines.append("  ".join(row))

    return "\n".join(lines)

def format_confusion_matrix_normalized(cm, class_names=DEFAULT_CLASS_NAMES, title="Confusion Matrix (row-normalized)"):
    # normalizza per riga (somma = 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, where=row_sums!=0)
    # arrotonda per una stampa più pulita
    cm_str = cm_norm.copy()
    return format_confusion_matrix(np.array([[f"{v:.2f}" for v in row] for row in cm_norm], dtype=object),
                                   class_names=class_names, title=title)


def set_seeds(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def slide_ce_loss(logits, y_int):
    # logits: (1, C) o (C,) — normalizziamo a (1,C)
    if logits.ndim == 1: logits = logits.unsqueeze(0)
    y = torch.tensor([y_int], device=logits.device)
    return F.cross_entropy(logits, y)

class ClassBalancedSampler(Sampler):
    """Inverse-frequency slide sampler (batch=1)."""
    def __init__(self, labels, num_samples=None, replacement=True):
        labels = np.asarray(labels)
        counts = np.bincount(labels)
        weights = 1.0 / counts[labels]
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_samples = int(num_samples) if num_samples is not None else len(labels)
        self.replacement = replacement
    def __iter__(self):
        idxs = torch.multinomial(self.weights, self.num_samples, replacement=self.replacement)
        return iter(idxs.tolist())
    def __len__(self): return self.num_samples

# ---------- train / eval ----------
def train_epoch(model, loader, optim, device, bag_weight=0.7, k_sample=8, subtyping=True, loss_fn=None):
    model.train(True)
    losses, y_true, y_pred = [], [], []
    #print(f"Training epoch on {len(loader)} slides...")
    for feats, label, _ in loader:
        X = feats[0].to(device)
        y = int(label[0].item())
        labels = torch.tensor([y], device=device)
        #print(f"Training on slide with label {y} and {X.shape[0]}, {X[0].shape} instances of {feats}")


        logits, Y_prob, Y_hat, A_raw, out = model(
            X, label=labels, instance_eval=True, return_features=False
        )
        # CE slide
        loss = loss_fn(logits, labels)
        #loss_inst = out.get("instance_loss", torch.tensor(0.0, device=device))
        loss_inst = out['instance_loss']
        loss = bag_weight * loss + (1.0 - bag_weight) * loss_inst


        optim.zero_grad()
        loss.backward()
        optim.step()

        pred = int(torch.argmax(Y_prob, dim=1).item())
        losses.append(float(loss.item()))
        y_true.append(y); y_pred.append(pred)

    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro")
    return np.mean(losses), acc, f1m

def train_fold(model, loader_tr, loader_va, optim, device, epochs=100):
    pass

@torch.inference_mode()
def eval_epoch(model, loader, device, bag_weight=0.7, num_classes=3, loss_fn=None):
    model.train(False)
    losses, y_true, y_pred, y_prob = [], [], [], []
    #print(f"Evaluating epoch on {len(loader)} slides...")
    for feats, label, _ in loader:
        X = feats[0].to(device)
        y = int(label[0].item())
        labels = torch.tensor([y], device=device)

        logits, Y_prob, Y_hat, A_raw, out = model(
            X, label=labels, instance_eval=True, return_features=False
        )
        loss = loss_fn(logits, labels)
        #loss_inst = out.get("instance_loss", torch.tensor(0.0, device=device))
        #loss = bag_weight * loss_slide + (1.0 - bag_weight) * loss_inst


        probs = Y_prob.squeeze(0).detach().cpu().numpy()  # (C,)
        pred = int(np.argmax(probs))

        losses.append(float(loss.item()))
        y_true.append(y); 
        y_pred.append(pred); 
        y_prob.append(probs)

    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average="macro")

    # AUC macro One-vs-Rest (se almeno 2 classi presenti)
    auc_macro = None
    try:
        if len(np.unique(y_true)) > 1:
            auc_macro = roc_auc_score(np.array(y_true), np.array(y_prob), multi_class='ovr', average='macro')
    except Exception:
        auc_macro = None

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    report = classification_report(y_true, y_pred, labels=list(range(num_classes)), digits=3, zero_division=0)
    return np.mean(losses), acc, f1m, auc_macro, cm, report

# ---------- split ----------
def stratified_splits(labels, val_ratio=0.2, seed=42):
    labels = np.array(labels)
    idx = np.arange(len(labels))
    n_splits = max(2, int(round(1/val_ratio)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    print(f"Stratified split: {n_splits} folds, val ratio ~ {val_ratio:.3f}")
    print(f"Folds: {skf.get_n_splits()} splits: {list(skf.split(idx, labels))}")
    #tr, va = next(skf.split(idx, labels))
    return list(skf.split(idx, labels))

# ---------- main ----------
def main(args):
    set_seeds(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"

    # dataset
    ds = H5BagsDataset(args.h5_dir, feature_key=args.feature_key)
    splits = stratified_splits(ds.labels, val_ratio=args.val_ratio, seed=args.seed)
    
    tr_idx, va_idx = splits[0]  # prendi il primo split
    print(f"Dataset: {len(ds)} slides | Train: {len(tr_idx)} | Val: {len(va_idx)}")
    print(f"Class distribution (train): {np.bincount([ds.labels[i] for i in tr_idx])}")
    print(f"Class distribution (val):   {np.bincount([ds.labels[i] for i in va_idx])}")
    print(f"Content of train slide 0: feats={ds[tr_idx[0]][0]}, label={ds[tr_idx[0]][1]}, meta={ds[tr_idx[0]][2]}")
    for i in range(len(ds)):
        print(f"tensor min and max are: {ds[i][0].min().item()}, {ds[i][0].max().item()}")

    # dataloaders (batch_size=1)
    if args.balanced:
        tr_labels = [ds.labels[i] for i in tr_idx]
        sampler = ClassBalancedSampler(tr_labels, num_samples=len(tr_idx), replacement=True)
        tr_loader = DataLoader(Subset(ds, tr_idx), batch_size=1, sampler=sampler)
    else:
        tr_loader = DataLoader(Subset(ds, tr_idx), batch_size=1, shuffle=True)
    va_loader = DataLoader(Subset(ds, va_idx), batch_size=1, shuffle=False)

    # infer feature dim
    with h5py.File(ds.paths[0], "r") as f:
        in_dim = f[args.feature_key].shape[1]

    # loss function
    loss_fn = SmoothTop1SVM(n_classes = 3)
    loss_fn = loss_fn.to(device)
    
    instance_loss_fn = SmoothTop1SVM(n_classes = 2)
    instance_loss_fn = instance_loss_fn.to(device)
    # model
    model = CLAM_MB(
        gate=True, size_arg="small", dropout=args.dropout, k_sample=args.B,
        n_classes=3, subtyping=True, embed_dim=in_dim, instance_loss_fn=instance_loss_fn
    ).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    # training loop
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "clam_mpm_best.pt"
    best_metric = -np.inf
    patience = args.patience

    for ep in range(1, args.epochs+1):
        tr_loss, tr_acc, tr_f1 = train_epoch(model, tr_loader, optim, device, bag_weight=args.bag_weight, k_sample=args.B, subtyping=True, loss_fn=loss_fn)
        va_loss, va_acc, va_f1, va_auc, cm, report = eval_epoch(model, va_loader, device, bag_weight=args.bag_weight, num_classes=3, loss_fn=loss_fn)

        # criterio di early stopping: F1 macro (robusto a sbilanciamento); fallback ad acc
        score = va_f1 if not np.isnan(va_f1) else va_acc

        print(f"[{ep:03d}] "
              f"train loss={tr_loss:.3f} acc={tr_acc:.3f} f1m={tr_f1:.3f} | "
              f"val   loss={va_loss:.3f} acc={va_acc:.3f} f1m={va_f1:.3f} auc={va_auc if va_auc is not None else 'NA'}")
        if ep % args.print_every == 0:
            print(format_confusion_matrix(cm, title="Confusion Matrix (val)"))
            print(format_confusion_matrix_normalized(cm,title="Confusion Matrix (val, row-normalized)"))
            print("Classification report (val):\n", report)

        if score > best_metric:
            best_metric = score
            torch.save(model.state_dict(), ckpt)
            patience = args.patience
        else:
            patience -= 1
            if patience <= 0:
                print("Early stopping.")
                break

    print(f"Best val metric={best_metric:.3f} | saved checkpoint → {ckpt}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5_dir", required=True, help="Cartella con .h5 (uno per WSI), es. data_h5/")
    ap.add_argument("--feature_key", default="features")
    ap.add_argument("--out_dir", default="../save/tmp_ckpts")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true")

    # ottimizzazione
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--dropout", type=float, default=0.25)

    # CLAM
    ap.add_argument("--B", type=int, default=8, help="top/bottom patches per branch")
    ap.add_argument("--lambda_inst", type=float, default=0.3, help="peso della loss istanza (c2)")
    ap.add_argument('--bag_weight', type=float, default=0.7, help='clam: weight coefficient for bag-level loss (default: 0.7)')
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--print_every", type=int, default=5)
    args = ap.parse_args()
    main(args)