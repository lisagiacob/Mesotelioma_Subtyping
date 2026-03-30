# Implementation Plan — SS-CLAM (Semi-Supervised CLAM)

This document provides the **step‑by‑step implementation plan** to integrate:
1. Slide-level pseudo‑labeling  
2. Bag-level consistency regularization  

into the baseline CLAM pipeline.

---

# 1. Prerequisites

Before starting the novel solution:
- Ensure CLAM baseline training works end‑to‑end.
- Verify preprocessing:
  - tissue segmentation  
  - patch extraction  
  - feature extraction into `.pt`/`.h5`  
- Ensure `labels.csv` is correct.

---

# 2. Step 1 — Baseline CLAM Training (Supervised)

1. Train CLAM on the labelled training set.
2. Save the best checkpoint (validation loss or F1 macro).
3. Evaluate on validation/test to establish the baseline.

**Output:**  
`baseline/best_checkpoint.pth`

---

# 3. Step 2 — Pseudo-Labeling (Self-Training)

### 3.1 Define “Unlabelled” Split
Use one of the two:
- **Option A**: real unlabelled WSIs  
- **Option B**: hold out 20–30% of labelled training slides and treat them as unlabelled

### 3.2 Generate Predictions
Run inference using the baseline CLAM:
- load `best_checkpoint.pth`
- obtain softmax probabilities for each unlabelled WSI
- save:
  - slide_id  
  - class probabilities  
  - predicted class  
  - max confidence  

### 3.3 Select High-Confidence Slides
Threshold τ (e.g., 0.9):

```
if max_confidence >= τ:
    assign pseudo-label = argmax(probabilities)
```

Save to:
- `pseudo_labels.csv`

### 3.4 Build Extended Dataset
Merge:
- `labels.csv`
- `pseudo_labels.csv`

Mark pseudo-labelled rows with a flag (`is_pseudo = 1`).

### 3.5 Retrain CLAM (Supervised on Extended Data)
Retrain using same configuration as baseline.
You can optionally reduce the weight of pseudo-labels in supervised loss.

**Output:**  
`ssl_stage1/checkpoint.pth`

---

# 4. Step 3 — Add Bag-Level Consistency Regularization

Modify the training loop of CLAM:

### 4.1 Create Two Bag Views
For each slide’s bag of patch features:

- **Weak augmentation**
  - remove 10–20% random patches
  - random flip  
- **Strong augmentation**
  - remove 30–40% patches
  - rotation 90° or slight jitter

### 4.2 Forward Pass (Twice)
```
p_w = model(B_weak)
p_s = model(B_strong)
```

### 4.3 Compute Loss Terms
- Supervised loss (cross entropy) for labeled + pseudo-labeled:
  - usually computed on `p_w` only

- Consistency loss:
\[
L_{cons} = KL(p_w \parallel p_s) + KL(p_s \parallel p_w)
\]

- Total loss:
\[
L = L_{sup} + \lambda L_{cons}
\]

Typical λ values: **0.1, 0.5, 1.0**

### 4.4 Training
Train for the same number of epochs as baseline.
Use early stopping on validation F1 macro.

**Output:**  
`ssl_stage2/checkpoint_ssclam.pth`

---

# 5. Step 4 — Experiments & Ablation

### Experiments to run
1. Baseline CLAM  
2. CLAM + pseudo-labeling  
3. CLAM + pseudo-labeling + consistency (SS‑CLAM)

### Metrics
- Accuracy
- F1 macro
- AUC OvR
- Recall per subtype (focus on Sarcomatoid)
- Confusion matrix

### Ablation
- λ = 0 → only self‑training
- No pseudo-label → only consistency regularization

---

# 6. Step 5 — Heatmap Analysis

For several representative WSIs:
- generate attention heatmaps for baseline vs SS‑CLAM
- compare:
  - stability
  - localisation quality
  - biological plausibility

---

# 7. Summary

**Deliverables produced:**
- Baseline CLAM
- Pseudo-labeled dataset
- Extended supervised CLAM
- SS‑CLAM (final model)
- Quantitative comparison
- Qualitative heatmap comparison

The pipeline is feasible, modular, and scientifically justified for a course project.

