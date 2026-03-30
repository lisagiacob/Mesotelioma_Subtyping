## Come far partire il job del modello CLAM baseline
Dal server, parto da login1

Lancio il job con: sbatch train_clam.slurm 

Per controllare lo status: squeue -u mla_group_02

Una volta partito, per guardare il log posso: less logs/mpm_clam_baseline-<jobid>.out (.err per gli errori)

# Pipeline per la Classificazione dei Sottotipi di Mesotelioma

In questa sezione descriviamo la pipeline completa per la classificazione dei tre
sottotipi istologici di mesotelioma pleurico maligno (Epithelioid, Biphasic,
Sarcomatoid) a partire da Whole Slide Images (WSI), utilizzando un approccio
di Multiple Instance Learning (MIL) con CLAM come modello di base e una
estensione self-supervised come novel solution.


## 1. Dataset e strategia di valutazione

Il dataset è costituito da 123 WSI etichettate a livello di vetrino:

- 96 WSI di tipo **E** (Epithelioid),
- 22 WSI di tipo **B** (Biphasic),
- 5 WSI di tipo **S** (Sarcomatoid).

Il dataset è quindi fortemente sbilanciato a favore della classe E e, soprattutto,
la classe S è estremamente rara. Per tenere conto di questo aspetto e al tempo
stesso valutare il modello in maniera robusta, utilizziamo una **3-fold
cross-validation stratificata** (a livello di paziente, se disponibile).

Per ogni fold:

- il dataset viene suddiviso in train, validation e test,
- viene garantita la presenza di almeno una WSI di tipo S in ogni fold di test
  (e, per quanto possibile, anche in validation),
- le slide appartengono a pazienti distinti tra train e test per evitare leakage.

Tutte le WSI disponibili vengono usate, senza downsampling delle classi:
con un dataset di partenza così piccolo, rimuovere ulteriori slide porterebbe
a una perdita significativa di informazione.

## 2. Pre-processing: segmentazione del tessuto e patch extraction

Le WSI sono immagini gigapixel, quindi non possono essere elaborate
direttamente da una CNN. Ogni WSI viene invece trattata come un **bag di
patch** più piccole.

### 2.1 Segmentazione del tessuto

Per ridurre il rumore e lo spreco computazionale dovuto allo sfondo, applichiamo
una semplice procedura di segmentazione del tessuto ispirata al workflow di CLAM:

1. La WSI viene convertita dallo spazio colore RGB a uno spazio più adatto
   alla sogliatura (ad esempio HSV o LAB).
2. Viene applicata una sogliatura sul canale di saturazione o luminosità per
   separare il tessuto dallo sfondo bianco.
3. Si applicano operazioni morfologiche (closing, opening) per rimuovere
   piccoli artefatti e chiudere eventuali buchi nella maschera.
4. Si ottiene così una maschera binaria “tessuto vs background” che definisce
   le regioni utili da cui estrarre patch.

Questo pre-processing riduce drasticamente il numero di patch provenienti da
zone non informative (sfondo, vetrino vuoto, artefatti).

### 2.2 Estrazione delle patch

Una volta ottenuta la maschera di tessuto, la WSI viene suddivisa in patch
regolari:

- ingrandimento: tipicamente **20×** (o il massimo disponibile compatibile
  con i vincoli di memoria),
- dimensione patch: ad esempio **256×256** pixel,
- stride: uguale alla dimensione della patch per il pre-processing standard
  (stride 256); stride più piccolo può essere usato per heatmap ad alta
  risoluzione.

Per ogni patch:

- si controlla che la percentuale di tessuto sia superiore a una soglia minima
  (ad es. 60%);
- le patch che non soddisfano questo requisito vengono scartate.

In questo modo, ogni WSI viene rappresentata come un insieme (bag) di patch:

\[
\text{WSI}_i \;\longrightarrow\; \{ x_{i1}, x_{i2}, \dots, x_{iN_i} \}
\]

dove \(x_{ij}\) è l’immagine della j-esima patch estratta dalla slide i-esima e
\(N_i\) è il numero di patch per quella slide.

## 3. Estrazione delle feature a livello di patch

Per ridurre la dimensionalità e permettere l’uso di modelli MIL efficienti,
ogni patch viene trasformata in un vettore di feature mediante una CNN
pre-addestrata.

Si segue il workflow tipico dei metodi MIL per digital pathology:

1. Si utilizza una CNN (ad esempio ResNet-50) inizializzata con pesi pre-addestrati.
2. Si rimuove il classificatore finale (fully connected).
3. Per ogni patch \(x_{ij}\) si calcola un vettore di embedding \(h_{ij} \in \mathbb{R}^D\),
   ad esempio con \(D = 1024\) o \(D = 2048\) a seconda del layer considerato.
4. Le feature di tutte le patch di una slide vengono salvate in un file (ad es. in
   formato HDF5) insieme alle coordinate della patch e a un identificatore di slide.

In questa fase, le patch vengono trattate indipendentemente: il legame tra
patch di una stessa WSI verrà recuperato successivamente nel modello MIL.

## 4. Modello di base: CLAM (Attention-based MIL)

Come baseline utilizziamo il framework **CLAM (Clustering-constrained
Attention Multiple Instance Learning)**. CLAM è un modello MIL che usa:

- un meccanismo di attenzione per assegnare un peso a ogni patch,
- un aggregatore attention-based per ottenere una rappresentazione a livello
  di slide,
- una componente di clustering a livello di patch per rafforzare le feature
  discriminative.

### 4.1 Architettura di CLAM

Dato il bag di feature per una slide:

\[
H_i = \{ h_{i1}, \dots, h_{iN_i} \} \subset \mathbb{R}^D
\]

CLAM applica:

1. **Rete di attenzione**: per ogni patch \(h_{ij}\), una piccola MLP produce
   un punteggio di attenzione \(a_{ij}\). Dopo una softmax sui patch della
   stessa slide, otteniamo dei pesi \(\alpha_{ij}\) che sommano a 1.
2. **Attention pooling**: la rappresentazione a livello di slide è una media
   pesata delle feature delle patch:

   \[
   z_i = \sum_{j=1}^{N_i} \alpha_{ij} \, h_{ij}
   \]

3. **Classificatore finale**: il vettore \(z_i\) viene passato a uno o più strati
   fully connected che producono i logits per le tre classi (E, B, S).

Il modello è addestrato con batch size pari a 1 slide (un bag per batch), come
tipico degli approcci MIL.

### 4.2 Funzione di loss in CLAM

CLAM combina due contributi di loss distinti:

1. **Loss a livello di slide** (\(L_{\text{slide}}\))  
   È una normale **cross-entropy** tra la predizione del modello per la
   slide e l’etichetta vera del vetrino. Dato il vettore dei logits \(y_i\)
   e la label vera \(c_i\):

   \[
   L_{\text{slide}} = \text{CE}(y_i, c_i)
   \]

   Questo termine guida l’apprendimento globale della classificazione
   E/B/S a livello di intera WSI.

   **Attenzione.** Considerando il forte sbilanciamento delle classi nel dataset,
   nella cross-entropy utilizziamo dei **pesi di classe** impostati come
   inversamente proporzionali alla frequenza delle classi, in modo da dare
   maggiore importanza agli errori su Biphasic e soprattutto su Sarcomatoid
   rispetto alla classe Epithelioid.

2. **Loss a livello di patch (clustering supervisionato)** (\(L_{\text{patch}}\))  
   L’idea di CLAM è sfruttare i punteggi di attenzione per creare delle
   pseudo-etichette patch-level:

   - le patch con attenzione più alta per una certa classe vengono trattate
     come pseudo-positive,
   - le patch con attenzione più bassa come pseudo-negative.

   Su queste patch selezionate viene definito un compito di **clustering
   supervisionato**, che mira a separare nello spazio delle feature le
   patch positive da quelle negative. Per farlo, CLAM utilizza una loss
   di tipo **SVM (smooth top-1)**, che rappresentiamo in modo astratto
   come \(L_{\text{patch}}\).

La loss totale è una combinazione pesata dei due contributi:

\[
L_{\text{tot}} = c_1 \cdot L_{\text{slide}} + c_2 \cdot L_{\text{patch}}
\]

dove tipicamente \(c_1\) è maggiore di \(c_2\), in modo da dare priorità alla
classificazione a livello di slide e usare il clustering patch-level come
regolarizzazione aggiuntiva.

### 4.3 Gestione dello sbilanciamento di classe

Dato lo sbilanciamento estremo del dataset (in particolare, la classe S è
molto rara), durante l’addestramento vengono adottate due strategie principali:

- **Pesi di classe nella cross-entropy**:  
  la loss \(L_{\text{slide}}\) viene calcolata con pesi inversamente proporzionali
  alla frequenza delle classi (classe S con peso maggiore).
- **Sampling bilanciato delle slide**:  
  la probabilità di estrarre una slide di una certa classe in training viene
  aumentata per le classi meno rappresentate, in modo da vedere più spesso
  esempi B e S durante l’addestramento.

## 5. Novel Solution: Self-Supervised Pretraining sulle patch 

Come novel solution proponiamo di sostituire il backbone pre-addestrato su
ImageNet con un encoder addestrato in modo **self-supervised** direttamente
sulle patch istologiche del dataset. L’obiettivo è sfruttare al meglio l’ampia
quantità di patch disponibili (molte di più del numero di slide) e ottenere
rappresentazioni più adatte al dominio istopatologico.

La soluzione si articola in due fasi:

1. **Fase 1 — Self-Supervised Learning (SSL) sulle patch**
2. **Fase 2 — MIL con CLAM usando l’encoder self-supervised**

### 5.1 Fase 1: Self-Supervised Learning sulle patch

In questa fase consideriamo tutte le patch estratte dalle WSI come dati
non supervisionati. L’idea è addestrare un encoder \(f_\theta\) che mappi
ogni patch in un embedding \(z \in \mathbb{R}^D\) tale che:

- due viste augmentate della **stessa** patch abbiano embedding simili,
- patch diverse abbiano embedding dissimili (nel caso di metodi contrastivi).

Per farlo possiamo utilizzare un framework self-supervised moderno, ad
esempio:

- **SimCLR** (contrastive learning) - we used this one,
- **BYOL**,
- oppure metodi simili a **DINO** per immagini.

Per ogni patch \(x\) generiamo due viste augmentate \(x'\) e \(x''\) applicando
trasformazioni realistiche ma variate, ad esempio:

- flip orizzontali e verticali,
- rotazioni,
- color jitter (luminosità, contrasto, saturazione),
- blur,
- leggere variazioni di stain (modifiche nello spazio colore che simulano
  variazioni di colorazione istologica).

L’encoder \(f_\theta\) (ad esempio una ResNet) produce le embedding
\(z' = f_\theta(x')\) e \(z'' = f_\theta(x'')\). La loss SSL (contrastiva o
simile) viene costruita per:

- avvicinare \(z'\) e \(z''\),
- allontanare le embedding di patch provenienti da immagini diverse (nei
  metodi contrastivi).

Dopo questa fase, disponiamo di un encoder \(f_\theta\) che ha imparato
rappresentazioni di patch coerenti con la morfologia istologica del dataset,
senza aver mai visto le etichette dei vetrini.

### 5.2 Fase 2: CLAM con encoder self-supervised

Nella seconda fase riutilizziamo l’encoder self-supervised nel modello MIL
CLAM.

1. Per ogni patch \(x_{ij}\) di ogni WSI, calcoliamo l’embedding
   \(h_{ij} = f_\theta(x_{ij})\).
2. Le embedding \(h_{ij}\) sostituiscono le feature estratte da un backbone
   ImageNet nella pipeline descritta nella Sezione 3.
3. CLAM viene addestrato come nella Sezione 4, utilizzando:
   - \(H_i = \{ h_{i1}, \dots, h_{iN_i} \}\) come bag di input,
   - la stessa funzione di loss combinata \(L_{\text{tot}} = c_1 L_{\text{slide}} +
     c_2 L_{\text{patch}}\),
   - le stesse strategie di bilanciamento di classe.

L’encoder \(f_\theta\) può essere:

- **congelato** (frozen) durante l’addestramento di CLAM, se si vuole
  separare completamente le due fasi,
- oppure **fine-tuned** parzialmente (ad esempio aggiornando solo gli
  ultimi blocchi) per adattare ulteriormente le feature al compito specifico
  di classificazione E/B/S.

### 5.3 Vantaggi attesi della soluzione self-supervised

L’uso di un encoder self-supervised sulle patch istologiche è motivato da:

- la distanza del dominio istologico rispetto alle immagini naturali di
  ImageNet;
- la disponibilità di un numero molto maggiore di patch rispetto al numero
  di WSI etichettate;
- la possibilità di sfruttare tutte le patch, incluse quelle provenienti da
  slide minoritarie, come segnale di pre-training.

Ci si attende che le embedding così ottenute:

- catturino pattern morfologici più rilevanti per l’istologia del mesotelioma;
- migliorino le prestazioni complessive di CLAM, in particolare sulle
  classi meno rappresentate (B e S);
- forniscano heatmap di attenzione più coerenti con le regioni tumorali e
  con i pattern tipici dei diversi sottotipi.

## 6. Interpretabilità: heatmap di attenzione

Indipendentemente dal backbone utilizzato (ImageNet o self-supervised),
il modello CLAM produce per ogni WSI dei punteggi di attenzione a livello
di patch. Questi punteggi possono essere rimappati alle coordinate originali
della WSI per generare una **heatmap di attenzione**:

1. per ciascuna patch si assegna un colore in funzione del peso di attenzione;
2. la patch viene disegnata nella posizione corrispondente nella WSI;
3. la heatmap viene sovrapposta all’immagine originale con una certa
   trasparenza.

Le heatmap permettono di verificare se il modello si concentra su aree
istologicamente plausibili (regioni tumorali, pattern epitelioidi vs
sarcomatoidi, componenti miste nei casi bifasici) e rappresentano un
importante strumento di interpretabilità per il patologo e per la discussione
clinica dei risultati.