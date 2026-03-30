import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class MesoPatchDataset(Dataset):
    def __init__(self, split_csv, split_column, root_dir, transform=None):
        """
        split_csv: percorso a 'splits_0.csv'
        split_column: 'train', 'val' o 'test'
        root_dir: '/home/mla_group_02/meso_png_dataset_TOTAL'
        """
        df = pd.read_csv(split_csv)
        # Prendiamo gli ID slide per lo split specifico (train, val o test)
        self.slide_ids = df[split_column].dropna().astype(str).tolist()
        self.root_dir = root_dir
        self.transform = transform
        
        self.samples = []
        # Mappa cartelle (E, B, S) -> Label numerica (0, 1, 2)
        class_map = {'0': 0, '1': 1, '2': 2}
        
        print(f"Indicizzazione {split_column}: filtraggio patch per {len(self.slide_ids)} slide...")

        for class_name, label in class_map.items():
            class_path = os.path.join(root_dir, class_name)
            if not os.path.exists(class_path): continue
            
            # Leggiamo tutti i file nella cartella della classe
            for fname in os.listdir(class_path):
                # Estraiamo lo slide_id (es: M-70 da M-70_p2915.png)
                slide_id = fname.split('_')[0]
                if slide_id in self.slide_ids:
                    self.samples.append((os.path.join(class_path, fname), label))
        
        print(f"Totale patch trovate per {split_column}: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label