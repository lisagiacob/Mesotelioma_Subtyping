# Deep Learning per la Classificazione dei Sottotipi di Mesotelioma Pleurico Maligno (MPM)

## Panoramica del progetto
Questo progetto sviluppa un modello di **deep learning debolmente supervisionato** basato su **Multiple Instance Learning (MIL)** con **meccanismo di attenzione**, per classificare i tre principali sottotipi istologici di **Mesotelioma Pleurico Maligno (MPM)** a partire da immagini istopatologiche a vetrino intero (**Whole Slide Images**, WSI).

### Sottotipi target
- **Epithelioid** – il più frequente (60–80%), con prognosi e risposta al trattamento migliori  
- **Sarcomatoid** – più raro (10–20%), aggressivo e resistente ai trattamenti  
- **Biphasic** – tipo misto (10–15%), con prognosi dipendente dalla componente sarcomatoide  

Un’accurata classificazione dei sottotipi è cruciale per la prognosi, la pianificazione terapeutica e l’arruolamento nei trial clinici.

---

## Workflow di sviluppo

### Preparazione del dataset
**Input:** immagini WSI e etichette a livello di vetrino (Epithelioid, Sarcomatoid, Biphasic).  
**Obiettivo:** creare un dataset bilanciato (es. 10 pazienti per classe).

**Passaggi:**
- Organizza i dati in questo modo:
dataset/
├── epithelioid/
├── sarcomatoid/
└── biphasic/

- Crea un file `labels.csv` con: `slide_id, label, file_path`  
- Se il dataset è troppo grande, seleziona un sottoinsieme rappresentativo.

**Strumenti:** `pandas`, `os`, `csv`

---

### Segmentazione del tessuto e estrazione delle patch
**Obiettivo:** estrarre patch di piccole dimensioni (es. 256×256 px) solo dalle regioni contenenti tessuto.

**Passaggi:**
1. Leggi le WSI con `OpenSlide`.  
2. Segmenta il tessuto (rimuovi lo sfondo bianco).  
3. Estrai patch regolari dalle aree di tessuto (es. ingrandimento 20×).  
4. Salva le patch o le loro coordinate.

**Strumenti:** `openslide`, `scikit-image`, `numpy`  
**Output:** cartelle di patch o file `.h5` contenenti le feature.

---

### Estrazione delle feature (CNN pre-addestrata)
**Obiettivo:** ottenere rappresentazioni compatte delle patch per ridurre la memoria e accelerare l’addestramento.

**Passaggi:**
- Usa una CNN pre-addestrata (es. `ResNet50`, `EfficientNet`, `ViT`).  
- Rimuovi il classificatore finale e utilizza le feature intermedie (1024–2048 dimensioni).  
- Salva le feature di ogni patch in formato `.pt` o `.h5`.

**Strumenti:** `torchvision.models`, `torch`, `h5py`  
**Output:** una matrice di feature per ogni slide (bag di istanze).

---

### Multiple Instance Learning (MIL)
**Obiettivo:** addestrare un modello che apprenda solo da etichette a livello di vetrino, selezionando automaticamente le regioni più rilevanti.

**Architettura base:**
1. Input: matrice di feature delle patch  
2. Livello di attenzione → calcola un peso per ogni patch  
3. Aggregazione pesata (attention pooling)  
4. Classificatore finale a 3 classi  

**Modello consigliato:**  
**CLAM (Mahmood Lab)** – interpretabile, multi-classe, data-efficient  
Repo ufficiale: [https://github.com/mahmoodlab/CLAM](https://github.com/mahmoodlab/CLAM)

**Strumenti:** `PyTorch`, `CLAM`  
**Output:** pesi del modello addestrato (`.pth`)

---

### Addestramento e validazione
**Setup:**
- Divisione: 80% train / 10% validation / 10% test  
- Loss: Cross-Entropy  
- Ottimizzatore: Adam (`lr = 1e-4`)  
- Epochs: 50–100  
- Early stopping e scheduler per il learning rate  

**Metriche:**
- Accuracy  
- F1-score macro  
- AUC (One-vs-Rest)  
- Matrice di confusione  

**Strumenti:** `torchmetrics`, `scikit-learn`

---

### Interpretabilità e visualizzazione
**Obiettivo:** capire *dove* il modello “guarda” durante la classificazione.

**Passaggi:**
- Genera **mappe di attenzione** con CLAM.  
- Sovrapponi le heatmap alle immagini WSI.  
- Confronta con le caratteristiche istologiche note dei sottotipi.

**Output:** heatmap che evidenziano le regioni più discriminative.  
**Strumenti:** `CLAM Visualizer`, `matplotlib`

---

### Benchmark con modelli CNN tradizionali
**Obiettivo:** confrontare le prestazioni del modello MIL con una CNN supervisionata.

**Passaggi:**
- Fine-tuning di una CNN standard (es. ResNet50 o ViT) su slide downsamplate.  
- Valuta con le stesse metriche.  
- Confronta con CLAM per analizzare vantaggi e limiti.

---

### Analisi finale e interpretazione clinica
**Obiettivo:** integrare i risultati computazionali con le conoscenze istopatologiche.

**Passaggi:**
- Riassumi le prestazioni per ogni classe.  
- Collega le regioni ad alta attenzione con i pattern morfologici noti:  
- *Epithelioid* → pattern tubulopapillare o trabecolare  
- *Sarcomatoid* → cellule fusate e stroma fibroso  
- *Biphasic* → mix delle due componenti  
- Discuti limiti e prospettive future (es. self-supervised pretraining, dataset più ampio).

---

## Estensioni possibili
- Aggiunta di **semi-supervised learning** (pseudo-labeling).  
- **Pretraining self-supervised** (SimCLR, DINO).  
- MIL basato su **Transformer**.  
- Validazione su **coorti cliniche indipendenti**.

---


