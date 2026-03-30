import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os, glob
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from PIL import Image
from sklearn.metrics import roc_curve, auc, accuracy_score
from sklearn.preprocessing import label_binarize

class RobustMesoDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform: img = self.transform(img)
        return img, label

def run_inference(slide_list, DATA_DIR, model, device, transform):
    samples = []
    for s_id in slide_list:
        # Pulizia ID slide per trovare i file PNG
        clean_id = s_id.split('-')[0] + '-' + s_id.split('-')[1] if '-' in s_id else s_id
        found = glob.glob(os.path.join(DATA_DIR, "*", f"{clean_id}_*.png"))
        for f in found:
            folder_label = int(os.path.basename(os.path.dirname(f)))
            # Mappatura: Disco (1=S, 2=B) -> CLAM (1=B, 2=S)
            label = 2 if folder_label == 1 else (1 if folder_label == 2 else 0)
            samples.append((f, label))
    
    if not samples: return None, None
    
    loader = DataLoader(RobustMesoDataset(samples, transform), batch_size=256, num_workers=8)
    all_probs = []
    all_labels = []
    slide_ids = []
    
    with torch.no_grad():
        for i, (imgs, labels) in enumerate(tqdm(loader, leave=False, desc="Inference")):
            outputs = model(imgs.to(device))
            p = torch.softmax(outputs, dim=1).cpu().numpy()
            all_probs.extend(p)
            all_labels.extend(labels.numpy())
            # Tracciamo l'ID della slide per ogni patch nel batch
            batch_samples = samples[i*256 : (i+1)*256]
            slide_ids.extend([os.path.basename(x[0]).split('_')[0] for x in batch_samples])

    # Aggregazione per slide (Mean Pooling delle probabilità)
    df_patch = pd.DataFrame(all_probs, columns=['p0', 'p1', 'p2'])
    df_patch['slide_id'] = slide_ids
    df_patch['label'] = all_labels
    
    slide_res = df_patch.groupby('slide_id').agg({'label':'first', 'p0':'mean', 'p1':'mean', 'p2':'mean'}).reset_index()
    
    y_true = slide_res['label'].values
    y_probs = slide_res[['p0', 'p1', 'p2']].values
    y_preds = np.argmax(y_probs, axis=1)
    
    # Calcolo AUC Macro
    aucs = []
    binary_labels = label_binarize(y_true, classes=[0, 1, 2])
    for i in range(3):
        if i in y_true and len(np.unique(y_true)) > 1:
            fpr, tpr, _ = roc_curve(binary_labels[:, i], y_probs[:, i])
            aucs.append(auc(fpr, tpr))
        else:
            aucs.append(np.nan)
    
    return np.nanmean(aucs), accuracy_score(y_true, y_preds)

if __name__ == "__main__":
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    DATA_DIR = '/home/mla_group_02/meso_png_dataset_TOTAL'
    SPLITS_DIR = '/home/mla_group_02/meso_clam_outputs_new/results/meso_CLAM_sb2_s1/'
    
    tf = transforms.Compose([
        transforms.Resize(224), 
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Prepariamo il modello (architettura)
    model = models.resnet50()
    model.fc = nn.Linear(model.fc.in_features, 3)

    summary_data = []

    for i in range(5):
        print(f"\n--- Valutazione Fold {i} ---")
        model_path = f'best_resnet50_fold_{i}.pth'
        
        if not os.path.exists(model_path):
            print(f"⚠️ Modello {model_path} non trovato. Lo salto.")
            continue
            
        # Carica il modello specifico del fold
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.to(DEVICE).eval()
        
        split_path = os.path.join(SPLITS_DIR, f'splits_{i}.csv')
        df_split = pd.read_csv(split_path)
        
        # Test e Validazione
        test_auc, test_acc = run_inference(df_split['test'].dropna(), DATA_DIR, model, DEVICE, tf)
        val_auc, val_acc = run_inference(df_split['val'].dropna(), DATA_DIR, model, DEVICE, tf)
        
        summary_data.append({
            'fold': i,
            'test_auc': test_auc,
            'test_acc': test_acc,
            'val_auc': val_auc,
            'val_acc': val_acc
        })

    # Risultati finali
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('benchmark_summary_resnet_multifold.csv', index=False)
    
    print("\n" + "="*50)
    print("REPORT FINALE BENCHMARK 2 (ResNet50 + Mean Pooling)")
    print("="*50)
    print(summary_df)
    print("-"*50)
    print(f"Mean Test Accuracy: {summary_df['test_acc'].mean():.4f} ± {summary_df['test_acc'].std():.4f}")
    print(f"Mean Test AUC:      {summary_df['test_auc'].mean():.4f} ± {summary_df['test_auc'].std():.4f}")
    print("="*50)