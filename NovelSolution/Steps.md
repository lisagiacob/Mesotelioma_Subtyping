# Self-Supervised Pre-training sulle patch

Non tocco nulla di patching / CLAM / heatmap.
Inserisco solo uno step extra tra “creo le patch" e “estraggo le feature con ResNet50”:
prima addestro un encoder sulle patch in modo self-supervised, poi uso quell’encoder in extract_features_fp.py al posto di ResNet50 pre-ImageNet.

## Cosa Resta Uguale
1.	create_patches_fp.py → genera
	- ./data/meso_patches/masks
	- ./data/meso_patches/patches
	- ./data/meso_patches/stitched  ￼
2.	create_splits_seq.py → crea gli split k-fold sulle slide (WSI).  ￼
3.	main.py / eval.py → training + evaluation CLAM sulle feature già estratte.

### Novel Solution:
patches PNG -> SSL pretraining encoder -> encoder salvato (.pth) -> extract_features_fp.py che usa questo encoder → feature .h5 -> CLAM 

# Lavoro:
## 1. Datset per il self supervised pre-training
Uso SOLO le patch di train!
Dopo 'python create_splits_seq.py --task meso_subtyping_project --seed 1 --k 5' avrò un CSV con le slide divise in train, val, test per ogni fold


1. Scelgo un fold - Sclgo il fold 0 - File degli split: 'splits/meso_subtyping_project_100/splits_0_bool.csv'
2. Prendo solo le WSI di train - M-10-E, M-100-E, M-103-E, M-11-E, M-110-E, M-113-E, M-120-E, M-124-E, M-1-B, M-104-B, M-105-B, M-112-B, M-121-B, M-101-S, M-114-S, M-65-S, M-86-S, M-86-S, M-87-S
3. Costruisco la lista di patch appartenenti a quelle WSI - Le patches vengono salvate (dopo essere state create dal codice del file 'create_patches_fp.py') in 'output_dir/patches/*.h5': un file HDF5 per WSI con le patch (e relative info),

### Creo una classe dataset per SSL
File 'SSL_Dataset.py'

## 2. Scelgo il modello per SSL
- SimCLR semplificato (NT-Xent loss): relativamente semplice, si integra bene con ResNet
- backbone: ResNet18 o ResNet50 da torchvision.models, iniziato da zero (no ImageNet), così è chiaro che il pretraining è tutto sulle patch di mesotelioma.

Pou faccio il training loop

## 3. Integro l’encoder SSL in extract_features_fp.py

## 4. Faccio girare l'intera pipeline con l'encoder
1. Step A – SSL pretraining
2. Step B – Feature extraction con encoder SSL
3. Step C – CLAM con le nuove feature
4. Step D – Eval e confronto