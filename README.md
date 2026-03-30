# Weakly Supervised Deep Learning for Mesothelioma Subtyping

![Heatmap](heatmaps.png)

This project presents a deep learning pipeline for the classification of malignant pleural mesothelioma (MPM) subtypes from whole-slide histopathology images (WSIs) using weakly supervised learning.

The approach is based on Multiple Instance Learning (MIL) and the CLAM framework, and includes a novel extension based on self-supervised contrastive learning using SimCLR.

The goal is to enable slide-level classification without requiring patch-level annotations, while improving feature representations through domain-specific pretraining.

## Problem

Whole Slide Images (WSIs) are extremely large (gigapixel) and contain heterogeneous tissue regions.

In real-world clinical settings, annotations are typically available only at the slide level, making standard supervised learning approaches impractical.

This project addresses this challenge using weakly supervised learning, where each WSI is treated as a bag of patches.

Our dataset is also limited (only 124 WSI) and extremely unbalanced:

- 96 WSI Epithelioid,
- 22 WSI Biphasic,
- 5 WSI Sarcomatoid.

## Approach

The project includes both a baseline weakly supervised pipeline and a novel solution.

Baseline pipeline:

* Patch extraction from WSIs after tissue segmentation
* Feature extraction using an ImageNet-pretrained ResNet50
* Attention-based Multiple Instance Learning using CLAM
* Model evaluation with 5-fold cross-validation
* Generation of attention heatmaps for interpretability

Novel solution:

* Self-supervised domain adaptation of the feature extractor using SimCLR
* Fine-tuning of an ImageNet-pretrained ResNet50 on histopathology patches before MIL training
* Feature extraction with the SimCLR-adapted encoder
* Downstream CLAM training on slide-level labels using the adapted features

The motivation behind the novel solution is the domain gap between natural images and histopathological tissue patterns. By adapting the feature extractor to the pathology domain before MIL training, the model is expected to produce more informative patch embeddings and more coherent attention maps. This is also the main contribution of the project.

## Results

The dataset is relatively small and strongly imbalanced, so results should be interpreted with caution.

Using 5-fold cross-validation, the baseline CLAM model achieved a mean test AUC (ROC) of 0.5556 and a mean test accuracy of 0.7455. The SimCLR-based novel solution achieved a slightly higher mean test AUC of 0.5944, with comparable accuracy (0.7455).

While some folds reached high AUC values (e.g. above 0.9), the variability across folds is significant, including cases of performance collapse. This indicates that the model is sensitive to data quality and distribution, which is expected given the small dataset size.

It is also important to note that AUC-ROC can be overly optimistic in strongly imbalanced settings, as it does not fully reflect performance on minority classes. Metrics such as precision-recall curves or class-specific performance would provide a more informative evaluation.

For comparison, a frozen-feature baseline with mean pooling performed poorly (mean accuracy 0.3091, mean macro AUC 0.3611), while a fully supervised ResNet50 achieved a mean test AUC of 0.5500 and a mean accuracy of 0.7818.

Overall, the results suggest that the MIL formulation combined with domain-adapted features is promising, but further validation on larger and more balanced datasets is necessary.

## Interpretability

The model produces attention heatmaps over WSIs, highlighting the regions that contribute most to the prediction.

Qualitative analysis showed that the SimCLR-based encoder tends to produce more coherent and better localized attention maps than the standard CLAM pipeline. In the report, the comparison on specimens M-86-S and M-100-S suggests that the novel solution highlights morphologically relevant regions more consistently than the baseline CLAM setup. This supports the idea that self-supervised domain adaptation improves not only the features used for classification but also the interpretability of the final MIL model.

## Pipeline Usage

### 1. Patch Extraction

```bash
python create_patches_fp.py \
  --source ./dataset \
  --save_dir ./data/meso_patches \
  --patch_size 256 \
  --seg \
  --preset meso.csv
```

Optional: refine segmentation using a custom process list

```bash
python create_patches_fp.py \
  --source ./dataset \
  --save_dir ./data/meso_patches \
  --patch_size 256 \
  --seg \
  --process_list process_list_fix.csv
```

Final patch extraction:

```bash
python create_patches_fp.py \
  --source ./dataset \
  --save_dir ./data/meso_patches \
  --patch_size 256 \
  --seg \
  --process_list process_list_fix.csv \
  --patch \
  --stitch
```

### 2. Feature Extraction

Using pretrained ResNet50:

```bash
CUDA_VISIBLE_DEVICES=0 python extract_features_fp.py \
  --data_h5_dir ./data/meso_patches \
  --data_slide_dir ./dataset \
  --csv_path ./dataset_csv/meso_subtyping.csv \
  --feat_dir ./data/meso_features_resnet \
  --batch_size 256 \
  --slide_ext .ndpi
```

Using the SimCLR fine-tuned encoder from the novel solution:

```bash
CUDA_VISIBLE_DEVICES=0 python extract_features_fp.py \
  --data_h5_dir ./data/meso_patches \
  --data_slide_dir ./dataset \
  --csv_path ./dataset_csv/meso_subtyping.csv \
  --feat_dir ./data/meso_features_resnet_finetuned \
  --batch_size 256 \
  --slide_ext .ndpi \
  --model_name resnet50_finetuned \
  --encoder_ckpt /path/to/checkpoint.pt
```

### 2b. Self-Supervised Pretraining with SimCLR

Before CLAM training, the novel solution fine-tunes the ResNet50 feature extractor using SimCLR on unlabeled histopathology patches. The self-supervised stage uses two augmented views of the same patch and optimizes the NT-Xent contrastive loss.

Main settings used in the project:

* Backbone: ResNet50 initialized from ImageNet weights
* Projection head: MLP with hidden dimension 512 and output dimension 128
* Input resolution: 224 x 224
* Optimizer: AdamW
* Learning rate: 3e-4
* Weight decay: 1e-4
* Scheduler: cosine annealing
* Epochs: 50
* Temperature: 0.2
* Maximum number of patches sampled per slide and epoch: 2048

The augmentation pipeline includes random resized crop, horizontal and vertical flips, color jitter, grayscale conversion, Gaussian blur, and normalization. After self-supervised fine-tuning, the encoder is reused for patch-level feature extraction before CLAM training.

### 3. Create Cross-Validation Splits

```bash
python create_splits_seq.py \
  --task meso_subtyping_project \
  --seed 1 \
  --k 5
```


### 4. Train CLAM Model

```bash
python main.py \
  --drop_out 0.25 \
  --early_stopping \
  --lr 2e-4 \
  --k 5 \
  --exp_code meso_CLAM_sb \
  --weighted_sample \
  --bag_loss ce \
  --inst_loss svm \
  --task meso_subtyping_project \
  --model_type clam_sb \
  --log_data \
  --subtyping \
  --data_root_dir ./data/ \
  --embed_dim 1024
```

### 5. Evaluate Model

```bash
python eval.py \
  --k 5 \
  --models_exp_code meso_CLAM_sb_s1 \
  --save_exp_code meso_CLAM_sb_s1_cv \
  --task meso_subtyping_project \
  --model_type clam_sb \
  --results_dir results \
  --data_root_dir ./data/ \
  --embed_dim 1024
```

### 6. Generate Heatmaps

```bash
python create_heatmaps.py --config config_meso.yaml
```

### 7. Run on Cluster (SLURM)

```bash
sbatch NovelSolution/meso_full_pipeline.slurm
```

## Tech Stack

* Python
* PyTorch
* CLAM
* OpenSlide
* NumPy
* Pandas
* Scikit-learn

## Future Work

* Larger and more balanced datasets
* More robust patch sampling strategies to reduce sensitivity to ambiguous or low-quality patches
* Stain normalization and stronger domain-specific augmentation
* Transformer-based MIL models
* Clinical validation on external cohorts
* Further stabilization of the self-supervised pretraining stage, especially on difficult folds with strong subtype overlap
