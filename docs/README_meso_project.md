# Project MLinAPP - Workflow using CLAM

This document describe the process to use the CLAM pipeline for our mesothelioma subtyping project, starting from the original WSI to the final evaluetion of the patches and their corressponding features, also by creating heatmaps directly overlaied on the slides.

## Create patches from WSI

The segmentation can be done in two separate steps: first creating the masks and then creating the patches using the masks.

### Create masks using new preset `meso.csv`

- `--source`: path to the folder containing the WSI slides
- `--save_dir`: path to save the generated patches
- `meso.csv`: is the preset used to set the devolt parameters used during the segmentation of the slides for this project, you can modify it or create a new one from the `presets/` folder

```bash
python create_patches_fp.py --source ./dataset --save_dir ./data/meso_patches --patch_size 256 --seg --preset meso.csv
```

### Adjust and regenerate masks if needed

As part of the first step you can adjust some parameters for a single or multiple slide to regenerate the masks by runnging again the previos command. To do so create a copy of the `process_list.csv` updating the parameters for the interested slides and set the **process** parameter to _1_ for the line corresponding to the slide you want to update.
Lastly run the repevious command with the new process list.

- `--process_list`: path to the csv file containing the list of slides to be processed with the updated parameters (see `process_list_fix.csv` for an example)

```bash
python create_patches_fp.py --source ./dataset --save_dir ./data/meso_patches --patch_size 256 --seg --process_list process_list_fix.csv
```

### Extract patches from WSI using the generated masks

Now for the second step run the following command to finally extreact the patches usign the generated masks that we have check ed and adjusted for every slide. You can also conbine the two steps together in one if you don't need to udate any parameters.

```bash
python create_patches_fp.py --source ./dataset --save_dir ./data/meso_patches --patch_size 256 --seg --process_list process_list_fix.csv --patch --stitch
```

The result of these steps wil produce inside the `./data/meso_patches/` the following three folders:

- `masks`: containing the generated masks in png format
- `patches`: containing the extracted patches in png format
- `stitched`: containing the stitched slides in png format for visual inspection

## Extract features from patches using pretrained model

With the newly creatd patches we can now extract the features using a pretrained CNN in this case ResNet50 (for other models refer to the original guide).

- `--data_h5_dir`: path to the folder containing the created patches in h5 format
- `--data_slide_dir`: path to the folder containing the original WSI slides
- `--csv_path`: path to the csv file containing the labels for each slide
- `--feat_dir`: path to save the extracted features

```bash
CUDA_VISIBLE_DEVICES=0 python extract_features_fp.py --data_h5_dir ./data/meso_patches --data_slide_dir ./dataset --csv_path ./dataset_csv/meso_subtyping.csv --feat_dir ./data/meso_features_resnet --batch_size 256 --slide_ext .ndpi
```

If you want to use the fine-tuned ResNet50 produced by the SSL step instead of the default ImageNet ResNet50, the feature extraction command stays the same except for the model name and checkpoint path:

```bash
CUDA_VISIBLE_DEVICES=0 python extract_features_fp.py --data_h5_dir ./data/meso_patches --data_slide_dir ./dataset --csv_path ./dataset_csv/meso_subtyping.csv --feat_dir ./data/meso_features_resnet_finetuned --batch_size 256 --slide_ext .ndpi --model_name resnet50_finetuned --encoder_ckpt /path/to/simclr_resnet50_finetuned_best_encoder.pt
```

This integration keeps the CLAM feature dimensionality at 1024, so the downstream CLAM training and evaluation commands can stay unchanged.

The result of this step will produce inside the `/data/meso_features_resnet` folder the following two folders:

- `h5_files`: containing the extracted feature along with the corresponding patch coordinates in `.h5` format
- `pt_files`: containing the just extracted features in `.pt` format for training pourposes

## Create splits for k-fold

In this step we create the k-fold splits staring from the csv file containg the labels for each slide, such file is located in the `dataset_csv/` folder and provided in the script in the the custom task section that can be choosen using the `--task` argument, this will also be the case of the following steps.

```bash
python create_splits_seq.py --task meso_subtyping_project --seed 1 --k 5
```

## Train CLAM model on CLAM_SB

For the training we will uste the following parameters:
(ancora da capire bene che parametri conviene usare e se usare il modello CLAM_SB o CLAM_MB)

```bash
python main.py --drop_out 0.25 --early_stopping --lr 2e-4 --k 5 --exp_code meso_CLAM_sb --weighted_sample --bag_loss ce --inst_loss svm --task meso_subtyping_project --model_type clam_sb --log_data --subtyping --data_root_dir ./data/ --embed_dim 1024
```

## Evaluate the model

After the training we can evaluate the model on every split using the following command:

- `--models_exp_code`: the name of the folder containing the trained models to be evaluated
- `--save_exp_code`: the name of the folder where to save the evaluation results

```bash
python eval.py --k 5 --models_exp_code meso_CLAM_sb_s1 --save_exp_code meso_CLAM_sb_s1_cv --task meso_subtyping_project --model_type clam_sb --results_dir results --data_root_dir ./data/ --embed_dim 1024
```

## Generate heatmaps

To generate heatmaps overlayed on the original WSI slide we can run the following sript using a custom configuration file for this project `config_meso.yaml` that can be found in the `heatmaps/configs/` folder.
Such configuration file is already adapted for this project and can be use as starting point for further, more specific, configurations, as for the `meso.csv` preset used in the first step.

```bash
python create_heatmaps.py --config config_meso.yaml
```


Per far girare la pipeline sul cluster usare il file 'meso_full_pipeline.slurm' che si trova in novel solution.

```bash
cd /home/mla_group_02/2025-machine-learning-in-applications-project-mla-2025-fp02
sbatch NovelSolution/meso_full_pipeline.slurm
```
