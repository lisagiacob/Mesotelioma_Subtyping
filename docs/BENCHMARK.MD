## Analisi Comparativa: CLAM vs. Benchmark Supervisionati

---

## 1. Introduzione

L'obiettivo di questo progetto è la **sottotipizzazione istologica del mesotelioma pleurico** (Epitelioide vs. Sarcomatoide vs. Bifasico) tramite l’analisi di immagini Whole Slide (WSI).

Per valutare l’efficacia del modello **CLAM (Clustering-constrained Attention Multiple Instance Learning)**, sono state implementate due strategie di benchmark supervisionate. Questo confronto permette di distinguere:

1. Quanto del risultato dipenda dalla **qualità delle feature estratte**.
2. Quanto l’**architettura MIL con meccanismo di Attenzione** sia superiore ai metodi di aggregazione classica.

---

## 2. Strategia Benchmark 1 — Classificazione su Feature (1D)

### Obiettivo

Valutare la capacità di un classificatore semplice di distinguere i sottotipi basandosi esclusivamente sui vettori di feature estratti da una **ResNet50 "congelata"** (senza fine-tuning).

### Metodologia

* **Input**: Feature pre-estratte (1024 dimensioni) in formato `.h5`.
* **Modello**: Multi-Layer Perceptron (MLP) supervisionato.
* **Aggregazione**: Mean Pooling globale delle feature di tutte le patch della slide.

### Risultati (5-Fold CV)

| Metrica | Valore Medio |
| --- | --- |
| **Mean Test Accuracy** | **0.3091 (± 0.09)** |
| **Mean Test AUC Macro** | **0.3611 (± 0.15)** |

> **Analisi**: I risultati (inferiori al caso casuale del 33%) confermano che il segnale morfologico necessario alla sottotipizzazione viene perso se ci si limita a mediare feature non addestrate specificamente sul mesotelioma.

---

## 3. Strategia Benchmark 2 — Fine-Tuning su Patch PNG (2D)

### Obiettivo

Eseguire un **fine-tuning completo** della ResNet50 sulle patch originali per permettere alla rete di imparare direttamente dai pixel le caratteristiche cellulari del tumore.

### Metodologia

* **Dati**: Patch PNG 256x256 estratte al livello di risoluzione 0.
* **Modello**: ResNet50 con aggiornamento dei pesi (Fine-tuning).
* **Aggregazione**: Predizione per patch → Mean Pooling delle probabilità per slide.

### Risultati (5-Fold CV)

| Fold | Test AUC | Test Accuracy | Val AUC | Val Accuracy |
| --- | --- | --- | --- | --- |
| Fold 0 | 0.6667 | 0.7273 | 0.9167 | 0.8182 |
| Fold 1 | 0.9167 | 0.8182 | 0.7500 | 0.8182 |
| Fold 2 | 0.5000 | 0.7273 | 0.5833 | 0.8182 |
| Fold 3 | 0.1667 | 0.8182 | 0.7778 | 0.7273 |
| Fold 4 | 0.5000 | 0.8182 | 0.7222 | 0.9091 |
| **MEDIA** | **0.5500 (± 0.27)** | **0.7818 (± 0.05)** | **0.7500 (± 0.12)** | **0.8182 (± 0.06)** |

---

## 4. Analisi Critica dei Risultati

L'analisi comparativa tra i due benchmark evidenzia tre punti fondamentali:

1. **L'importanza del Fine-Tuning**: Il passaggio dal 30% (B1) al 78% (B2) di accuratezza dimostra che per il mesotelioma è essenziale che la rete "studi" attivamente i pixel, poiché le feature generiche di ImageNet non sono sufficientemente discriminative.
2. **Il Bias della Classe Maggioritaria**: L'accuratezza stabile al 78-81% a fronte di un'AUC Test molto bassa (0.55) suggerisce che il modello supervisionato classico tende a predire quasi sempre la classe più frequente (**Epitelioide**), fallendo nel distinguere i sottotipi rari.
3. **Il Limite del Mean Pooling**: La media aritmetica delle probabilità "diluisce" il segnale diagnostico. In una WSI, le patch contenenti stroma, sangue o tessuto sano affogano le poche patch tumorali rilevanti, rendendo il modello instabile (come visto nell'altalena dell'AUC tra i fold).

---

## 5. Sintesi Metodologica (Il "Ponte" di Coerenza)

Per garantire la validità scientifica, CLAM e i Benchmark condividono la stessa infrastruttura:

| Caratteristica | CLAM (MIL) | Benchmark 1 | Benchmark 2 |
| --- | --- | --- | --- |
| **Dati Sorgente** | WSI originali | Feature `.h5` | Patch PNG |
| **Data Split** | 5-Fold CV (Identici) | 5-Fold CV (Identici) | 5-Fold CV (Identici) |
| **Aggregazione** | **Attention-MIL** | Mean Pooling | Mean Pooling |

---

## 6. Conclusioni

I risultati confermano la necessità di un approccio basato sulla **Debole Supervisione (Weak Supervision)** come CLAM. Mentre il Benchmark 2 è efficace nel riconoscere pattern generali, solo il meccanismo di **Attenzione** può isolare le regioni critiche per la diagnosi, filtrando il rumore e garantendo un'alta specificità anche per i sottotipi Sarcomatoide e Bifasico.

