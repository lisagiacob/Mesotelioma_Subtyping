#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.metrics import accuracy_score, roc_curve, auc
from torch.utils.data import Dataset, DataLoader
from imblearn.over_sampling import RandomOverSampler
from tqdm import tqdm

# --- CONFIGURAZIONE PERCORSI ---
H5_FEAT_DIR = "/home/mla_group_02/meso_clam_outputs_new/data/meso_features_resnet/h5_files"
CSV_PATH = "./dataset_csv/meso_subtyping_fixed.csv"
SPLITS_DIR = "/home/mla_group_02/meso_clam_outputs_new/results/meso_CLAM_sb2_s1/"

# Parametri Iperparametri
BATCH_SIZE = 16
EPOCHS = 70 
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- CLASSI E MODELLI ---

class SlideFeaturesDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.from_numpy(features).float()
        self.labels = torch.from_numpy(labels).long()
    def __len__(self): return len(self.features)
    def __getitem__(self, idx): return self.features[idx], self.labels[idx]

class CNN1DClassifier(nn.Module):
    def __init__(self, input_dim, num_classes=3):
        super().__init__()
        # Tratta il vettore aggregato come una sequenza 1D
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, num_classes)
        )
    def forward(self, x):
        x = x.unsqueeze(1) # [Batch, 1, Input_Dim]
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# --- 1. CARICAMENTO E AGGREGAZIONE FEATURE ---

print("Step 1: Caricamento e aggregazione feature da .h5...")
features_dict = {}
for h5_file in tqdm(os.listdir(H5_FEAT_DIR)):
    if h5_file.endswith(".h5"):
        slide_id = h5_file.replace(".h5", "")
        with h5py.File(os.path.join(H5_FEAT_DIR, h5_file), "r") as f:
            feats = f['features'][:]
            # Aggregazione Statistica: Media, Deviazione Standard e Massimo
            feat_agg = np.concatenate([
                feats.mean(axis=0), 
                feats.std(axis=0), 
                feats.max(axis=0)
            ])
            features_dict[slide_id] = feat_agg

# Caricamento etichette dal CSV originale
df_main = pd.read_csv(CSV_PATH)
# Creiamo un dizionario slide_id -> label per accesso rapido
label_map = dict(zip(df_main['slide_id'], df_main['label']))

# --- 2. LOOP SUI FOLD (SPLIT DI CLAM) ---

fold_metrics = []

print(f"\nStep 2: Inizio valutazione su 5 fold (Split CLAM)...")

for fold in range(5):
    split_path = os.path.join(SPLITS_DIR, f"splits_{fold}.csv")
    if not os.path.exists(split_path):
        print(f"Attenzione: Split {fold} non trovato in {split_path}")
        continue
        
    df_split = pd.read_csv(split_path)
    
    # Estrazione ID per Train (usiamo train + val per addestrare il benchmark) e Test
    train_ids = df_split['train'].dropna().tolist()
    val_ids = df_split['val'].dropna().tolist()
    test_ids = df_split['test'].dropna().tolist()
    
    train_val_ids = train_ids + val_ids
    
    # Funzione interna per filtrare dati esistenti
    def get_data_from_ids(id_list):
        X, y = [], []
        for sid in id_list:
            if sid in features_dict and sid in label_map:
                X.append(features_dict[sid])
                y.append(label_map[sid])
        return np.array(X), np.array(y)

    X_train_raw, y_train_raw = get_data_from_ids(train_val_ids)
    X_test_raw, y_test_raw = get_data_from_ids(test_ids)

    # Label Encoding (Coerente: Epitelioide, Sarcomatoide, Bifasico)
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)
    n_classes = len(le.classes_)

    # --- NORMALIZZAZIONE (Dentro il fold per evitare leakage) ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # --- OVERSAMPLING (Bilanciamento classi nel training) ---
    ros = RandomOverSampler(random_state=42)
    X_train_res, y_train_res = ros.fit_resample(X_train, y_train)

    # DataLoader
    train_loader = DataLoader(SlideFeaturesDataset(X_train_res, y_train_res), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(SlideFeaturesDataset(X_test, y_test), batch_size=BATCH_SIZE)

    # Inizializzazione Modello
    model = CNN1DClassifier(input_dim=X_train.shape[1], num_classes=n_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)

    # --- TRAINING LOOP ---
    for epoch in range(EPOCHS):
        model.train()
        l_total = 0
        for f, l in train_loader:
            f, l = f.to(DEVICE), l.to(DEVICE)
            optimizer.zero_grad()
            out = model(f)
            loss = criterion(out, l)
            loss.backward()
            optimizer.step()
            l_total += loss.item()
        scheduler.step(l_total/len(train_loader))

    # --- EVALUATION ---
    model.eval()
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for f, l in test_loader:
            f = f.to(DEVICE)
            logits = model(f)
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(l.numpy())
    
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    all_preds = np.argmax(all_probs, axis=1)

    # Metriche del Fold
    acc = accuracy_score(all_labels, all_preds)
    
    # AUC Macro (Logica nanmean per gestire classi mancanti nel test set)
    aucs = []
    binary_labels = label_binarize(all_labels, classes=range(n_classes))
    for class_idx in range(n_classes):
        if class_idx in all_labels:
            fpr, tpr, _ = roc_curve(binary_labels[:, class_idx], all_probs[:, class_idx])
            aucs.append(auc(fpr, tpr))
        else:
            aucs.append(np.nan)
    
    auc_macro = np.nanmean(aucs)
    fold_metrics.append({'acc': acc, 'auc': auc_macro})
    
    print(f"FOLD {fold} concluso | Test Acc: {acc:.4f} | Test AUC: {auc_macro:.4f}")

# --- RISULTATI FINALI ---

mean_acc = np.mean([m['acc'] for m in fold_metrics])
std_acc = np.std([m['acc'] for m in fold_metrics])
mean_auc = np.mean([m['auc'] for m in fold_metrics])
std_auc = np.std([m['auc'] for m in fold_metrics])

print(f"\n" + "="*30)
print(f"   SINTESI BENCHMARK 1 (1D)")
print(f"="*30)
print(f"Mean Accuracy  : {mean_acc:.4f} (+/- {std_acc:.4f})")
print(f"Mean AUC Macro : {mean_auc:.4f} (+/- {std_auc:.4f})")
print(f"="*30)