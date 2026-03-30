import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms
from dataset_custom import MesoPatchDataset
import os
import pandas as pd

# --- CONFIGURAZIONE ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SPLITS_DIR = 'splits/meso_subtyping_project_100/' # Cartella dove si trovano splits_0.csv, splits_1.csv...
DATA_DIR = '/home/mla_group_02/meso_png_dataset_TOTAL'
BATCH_SIZE = 128
EPOCHS = 3 
LR = 1e-4

# Trasformazioni
train_transforms = transforms.Compose([
    transforms.Resize(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Pesi per bilanciamento (E=0, S=1, B=2)
class_weights = torch.tensor([1.0, 4.0, 4.0]).to(DEVICE)

# --- LOOP SUI 5 FOLD ---
for fold in range(5):
    print(f"\n" + "="*40)
    print(f"INIZIO TRAINING FOLD {fold}/4")
    print("="*40)
    
    split_path = os.path.join(SPLITS_DIR, f'splits_{fold}.csv')
    
    if not os.path.exists(split_path):
        print(f"Errore: Split {split_path} non trovato. Salto il fold.")
        continue

    # Inizializzazione Dataset per questo specifico Fold
    train_set = MesoPatchDataset(split_path, 'train', DATA_DIR, transform=train_transforms)
    val_set = MesoPatchDataset(split_path, 'val', DATA_DIR, transform=val_transforms)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)

    # Inizializzazione Modello (Reset dei pesi a ogni fold)
    model = models.resnet50(weights='IMAGENET1K_V1')
    model.fc = nn.Linear(model.fc.in_features, 3) 
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # Training Loop
    for epoch in range(EPOCHS):
        model.train()
        print(f"\nFold {fold} - Epoca {epoch+1}/{EPOCHS}")
        
        running_loss = 0.0
        for i, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            if i % 100 == 0:
                print(f"Batch {i}/{len(train_loader)} - Loss: {loss.item():.4f}")

        # Validazione veloce a fine epoca
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        acc = 100 * correct / total
        print(f"Accuratezza Validazione Fold {fold} Epoca {epoch+1}: {acc:.2f}%")

    # Salvataggio modello specifico per il fold
    save_path = f"best_resnet50_fold_{fold}.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Modello salvato: {save_path}")

print("\n TRAINING MULTI-FOLD COMPLETATO!")