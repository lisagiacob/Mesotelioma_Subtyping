import os
import pandas as pd
import openslide
from tqdm import tqdm
from PIL import Image

# --- CONFIGURAZIONE ---
CSV_PATH = "dataset_csv/meso_subtyping_fixed.csv"
DATA_ROOT = "/home/mla_group_02/Dataset"  # Cartella dove sono gli .ndpi
OUTPUT_DIR = "/home/mla_group_02/benchmark_outputs/thumbnails_224"
IMG_SIZE = 224  # Dimensione standard per ResNet

def create_thumbnails():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    df = pd.read_csv(CSV_PATH)
    print(f"--> Inizio creazione thumbnails per {len(df)} slide...")
    print(f"--> Destinazione: {OUTPUT_DIR}")

    success_count = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        slide_id = str(row['slide_id'])
        
        # Gestione estensioni (se nel csv c'è o non c'è .ndpi)
        if slide_id.endswith('.ndpi'):
            filename = slide_id
            save_name = slide_id.replace('.ndpi', '.png')
        else:
            filename = slide_id + ".ndpi"
            save_name = slide_id + ".png"

        slide_path = os.path.join(DATA_ROOT, filename)
        save_path = os.path.join(OUTPUT_DIR, save_name)

        # Se esiste già, saltiamo
        if os.path.exists(save_path):
            success_count += 1
            continue

        if not os.path.exists(slide_path):
            # Prova a cercare nelle sottocartelle se non è nella root
            found = False
            for root, dirs, files in os.walk(DATA_ROOT):
                if filename in files:
                    slide_path = os.path.join(root, filename)
                    found = True
                    break
            if not found:
                print(f"SKIP: Slide {filename} non trovata.")
                continue

        try:
            # Apre la slide e prende la miniatura
            slide = openslide.OpenSlide(slide_path)
            # get_thumbnail è molto veloce e ottimizzato
            thumb = slide.get_thumbnail((IMG_SIZE, IMG_SIZE)).convert('RGB')
            thumb.save(save_path)
            slide.close()
            success_count += 1
        except Exception as e:
            print(f"ERRORE su {filename}: {e}")

    print(f"--> Completato! Create {success_count}/{len(df)} immagini.")

if __name__ == "__main__":
    create_thumbnails()