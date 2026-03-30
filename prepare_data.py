# prepare_data.py
import os
import argparse
import pandas as pd
import openslide
from PIL import Image
from tqdm import tqdm

def save_downsampled_wsi(wsi_path, output_dir, slide_id, downsample_level):
    """Carica una WSI, estrae un'immagine a bassa risoluzione e la salva come JPG."""
    try:
        wsi = openslide.OpenSlide(wsi_path)
    except Exception as e:
        print(f"Errore nell'apertura della slide {slide_id}: {e}")
        return False

    # Assicurati di non superare il livello massimo disponibile
    target_level = min(downsample_level, wsi.level_count - 1)

    try:
        level_dim = wsi.level_dimensions[target_level]
        img = wsi.read_region((0, 0), target_level, level_dim)
        wsi.close()

        img = img.convert("RGB")
        output_filepath = os.path.join(output_dir, f"{slide_id}.jpg")
        img.save(output_filepath, quality=85)
        return True

    except Exception as e:
        print(f"Errore nella lettura/salvataggio di {slide_id}: {e}")
        if 'wsi' in locals() and wsi:
            wsi.close()
        return False

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='WSI Downsampling and Preparation')
    parser.add_argument('--csv_path', type=str, required=True, help='Percorso al file labels.csv (deve contenere slide_id e label)')
    parser.add_argument('--wsi_root_dir', type=str, required=True, help='Directory root delle WSI (.svs, .ndpi, ecc.)')
    parser.add_argument('--output_dir', type=str, default='DATA_DOWNSAMPLED', help='Directory dove salvare le immagini a bassa risoluzione')
    parser.add_argument('--slide_ext', type=str, default='.ndpi', help='Estensione dei file WSI')
    parser.add_argument('--downsample_level', type=int, default=4, help='Livello di downsample da usare (0=massima risoluzione)')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    
    labels_df = pd.read_csv(args.csv_path)
    print(f"Inizio downsampling di {len(labels_df)} slides...")

    for index, row in tqdm(labels_df.iterrows(), total=len(labels_df)):
        slide_id = row['slide_id'] 
        wsi_filename = slide_id + args.slide_ext
        wsi_path = os.path.join(args.wsi_root_dir, wsi_filename)

        if os.path.exists(wsi_path):
            save_downsampled_wsi(wsi_path, args.output_dir, slide_id, args.downsample_level)
        # Se non esiste, il sistema continua a provare per le altre slide

    print("--- Pre-elaborazione completata ---")