import h5py
import os
import openslide
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ==================================================
# Configurazione DEFINITIVA con RESUME
# ==================================================
H5_DIR = "/home/mla_group_02/meso_clam_outputs_new/data/meso_patches/patches" 
WSI_DIR = "/home/mla_group_02/Dataset"  
OUT_DIR = "/home/mla_group_02/meso_png_dataset_TOTAL"   
PATCH_SIZE = 256              

os.makedirs(OUT_DIR, exist_ok=True)

def extract_all_patches_from_slide(slide_id, label):
    slide_id = str(slide_id).strip()
    class_dir = os.path.join(OUT_DIR, str(label))
    os.makedirs(class_dir, exist_ok=True)

    # --- LOGICA DI RESUME ---
    # Controlliamo se esiste almeno la prima patch di questa slide
    # Se esiste "M-1_p0.png", assumiamo che la slide sia già stata processata
    if os.path.exists(os.path.join(class_dir, f"{slide_id}_p0.png")):
        return True, 0, True # Slide saltata (già fatta)

    h5_path = os.path.join(H5_DIR, f"{slide_id}.h5")
    slide_path = None
    for ext in ['.ndpi', '.svs', '.NDPI', '.SVS']:
        temp_path = os.path.join(WSI_DIR, slide_id + ext)
        if os.path.exists(temp_path):
            slide_path = temp_path
            break
    
    if not slide_path or not os.path.exists(h5_path):
        return False, f"File non trovati per {slide_id}", False

    try:
        with h5py.File(h5_path, "r") as f:
            coords = f['coords'][:] 

        wsi = openslide.OpenSlide(slide_path)
        for i, (x, y) in enumerate(coords):
            # Estrazione
            patch = wsi.read_region((x, y), 0, (PATCH_SIZE, PATCH_SIZE)).convert('RGB')
            patch.save(os.path.join(class_dir, f"{slide_id}_p{i}.png"))
        
        wsi.close()
        return True, len(coords), False
    except Exception as e:
        return False, str(e), False

# ==================================================
# Esecuzione
# ==================================================
df = pd.read_csv("./dataset_csv/meso_subtyping_fixed.csv")

print(f"Inizio/Ripristino estrazione su {len(df)} slide.")

total_extracted = 0
skipped = 0

for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing Slides"):
    success, info, is_skipped = extract_all_patches_from_slide(row['slide_id'], row['label'])
    
    if is_skipped:
        skipped += 1
    elif success:
        total_extracted += info
    else:
        print(f"\n[ERRORE] {row['slide_id']}: {info}")

print(f"\n--- Riepilogo ---")
print(f"Slide già presenti (saltate): {skipped}")
print(f"Slide elaborate in questa sessione: {len(df) - skipped}")
print(f"Patch totali aggiunte: {total_extracted}")