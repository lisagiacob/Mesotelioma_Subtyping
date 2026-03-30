#!/bin/bash
#SBATCH --job-name=meso_clam_gpu
#SBATCH --partition=gpu_a40     # GPU A40, 120h
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:4
#SBATCH --time=23:59:00
#SBATCH --output=/home/mla_group_02/meso_clam_outputs_novel/logs/slurm_%j.out
#SBATCH --error=/home/mla_group_02/meso_clam_outputs_novel/logs/slurm_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s328373@studenti.polito.it

# --------- SETUP --------- #

module purge

module load anaconda/3                 # <-- o il modulo corretto sul tuo cluster
# conda activate meso-clam             # <-- oppure: source activate <env>
source ~/venv/mlapp/bin/activate
# source activate meso-clam              # adatta al nome del tuo env

DATASET_DIR="${HOME}/Dataset"
OUTPUT_ROOT="${HOME}/meso_clam_outputs_novel"
DATA_DIR="${OUTPUT_ROOT}/data"
PATCHES_DIR="${DATA_DIR}/meso_patches"
FEATURES_DIR="${DATA_DIR}/meso_features_resnet"
CSV_DIR="./dataset_csv"
RESULTS_DIR="${OUTPUT_ROOT}/results"
TASK=meso_subtyping_project

echo "Running on $(hostname)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
nvidia-smi || echo "nvidia-smi not available"

# parametro di comodo: stage (all, features, splits, train, eval, heatmaps)
STAGE=${1:-all}
echo "STAGE = ${STAGE}"

run_features() {
  echo "===> STEP 2: extract features (ResNet) "
  python extract_features_fp.py \
    --data_h5_dir "${PATCHES_DIR}" \
    --data_slide_dir "${DATASET_DIR}" \
    --csv_path "${CSV_DIR}/meso_subtyping_fixed.csv" \
    --feat_dir "${FEATURES_DIR}" \
    --batch_size 256 \
    --slide_ext .ndpi \
    --model_name resnet50_finetuned \
    --encoder_ckpt /home/mla_group_02/test_novel_solution/novel_outputs/simclr_resnet50_finetuned_best_encoder.pt
}

run_splits() {
  echo "===> STEP 3: create k-fold splits"
  python create_splits_seq.py \
    --task "${TASK}" \
    --seed 1 \
    --k 5
}

run_train() {
  echo "===> STEP 4: train CLAM (clam_sb)"
  python main.py \
    --drop_out 0.25 \
    --early_stopping \
    --lr 2e-4 \
    --k 5 \
    --exp_code meso_CLAM_sb1 \
    --weighted_sample \
    --bag_loss ce \
    --inst_loss svm \
    --task "${TASK}" \
    --results_dir "${RESULTS_DIR}" \
    --model_type clam_sb \
    --log_data \
    --subtyping \
    --data_root_dir "${DATA_DIR}" \
    --embed_dim 1024 \
    --max_epochs 200
}

run_eval() {
  echo "===> STEP 5: evaluate model"
  python eval.py \
    --k 5 \
    --models_exp_code meso_CLAM_sb1_s1 \
    --save_exp_code meso_CLAM_sb1_s1_cv \
    --task "${TASK}" \
    --model_type clam_sb \
    --results_dir "${RESULTS_DIR}" \
    --data_root_dir "${DATA_DIR}" \
    --embed_dim 1024
}

run_heatmaps() {
  echo "===> STEP 6: create heatmaps"
  python create_heatmaps.py \
    --config_file meso_heatmaps.yaml
}

case "${STAGE}" in
  features)
    run_features
    ;;
  splits)
    run_splits
    ;;
  train)
    run_train
    ;;
  eval)
    run_eval
    ;;
  heatmaps)
    run_heatmaps
    ;;
  all)
    run_features
    run_splits
    run_train
    run_eval
    # run_heatmaps
    ;;
  *)
    echo "Unknown STAGE=${STAGE}"
    exit 1
    ;;
esac

echo "Done STAGE=${STAGE}"
