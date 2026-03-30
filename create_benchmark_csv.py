import pandas as pd
import h5py
import os
from tqdm import tqdm
import sys

# --- CONFIGURAZIONE PERCORSI ---
BASE_PATH = os.path.dirname(os.path.abspath(__file__)) 
HOME_PATH = os.path.expanduser("~") 

ROOT_DIR = os.path.join(HOME_PATH, 'meso_clam_outputs', 'data', 'meso_patches', 'patches')
LABELS_WSI_PATH = os.path.join(BASE_PATH, 'dataset_csv', 'meso_subtyping.csv') 
OUTPUT_CSV = os.path.join(BASE_PATH, 'dataset_csv', 'patch_level_benchmark.csv') 

def generate_patch_list(root_dir, labels_wsi_path, output_csv):
    LABEL_MAP = {'E': 0, 'B': 1, 'S': 2}  # valori numerici coerenti con PyTorch
    
    try:
        wsi_labels = pd.read_csv(labels_wsi_path)
        print(f"DEBUG: Etichette WSI caricate con successo da {labels_wsi_path}") 

        wsi_labels['slide_base'] = wsi_labels['slide_id'].apply(
            lambda x: '-'.join(str(x).split('-')[:2])
        )
        wsi_labels['label'] = wsi_labels['label'].map(LABEL_MAP)
        wsi_labels.set_index('slide_base', inplace=True)
        
    except FileNotFoundError:
        print(f"ERRORE: File etichette WSI non trovato in {labels_wsi_path}")
        sys.exit(1) 
    
    if not os.path.isdir(root_dir):
        print(f"ERRORE: Cartella coordinate H5 non trovata: {root_dir}")
        sys.exit(1)

    patch_list = []
    h5_files = [f for f in os.listdir(root_dir) if f.endswith('.h5')]
    print(f"Trovati {len(h5_files)} file H5 con coordinate. Inizio elaborazione...")
    
    for filename in tqdm(h5_files, desc="Creazione lista patch"):
        slide_base_id = os.path.splitext(filename)[0]
        if slide_base_id not in wsi_labels.index:
            continue
            
        wsi_label = int(wsi_labels.loc[slide_base_id, 'label'])
        full_path = os.path.join(root_dir, filename)
        try:
            with h5py.File(full_path, 'r') as f:
                coords = f['coords'][:] 
        except Exception as e:
            print(f"Errore nel caricare il file H5 per {slide_base_id}: {e}, saltato.")
            continue
            
        for x, y in coords:
            patch_list.append({
                'slide_id': slide_base_id, 
                'x_coord': int(x),
                'y_coord': int(y),
                'label': int (wsi_label)
            })

    if patch_list:
        patch_df = pd.DataFrame(patch_list)
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        patch_df.to_csv(output_csv, index=False)
        print(f"\n✅ Creato il dataset supervisionato con {len(patch_df)} righe in {output_csv}")
    else:
        print("\n❌ Nessuna patch elaborata.")

if __name__ == '__main__':
    generate_patch_list(ROOT_DIR, LABELS_WSI_PATH, OUTPUT_CSV)
