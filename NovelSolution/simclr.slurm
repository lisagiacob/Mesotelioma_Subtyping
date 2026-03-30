#!/bin/bash
#SBATCH --job-name=simclr_meso
#SBATCH --partition=gpu_a40_ext
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=5-00:00:00
#SBATCH --output=/home/mla_group_02/test_novel_solution/novel_outputs/slurm_%j.out
#SBATCH --error=/home/mla_group_02/test_novel_solution/novel_outputs/slurm_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s328373@studenti.polito.it

module load anaconda/3
source ~/venv/mlapp/bin/activate

export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1

cd /home/mla_group_02/test_novel_solution/2025-machine-learning-in-applications-project-mla-2025-fp02

echo "Lancio del pre-training SSL alle: $(date)"

python3 -u NovelSolution/SSL_meso.py \
  --data_h5_dir /home/mla_group_02/meso_clam_outputs/data/meso_patches \
  --wsi_dir /home/mla_group_02/Dataset \
  --save_dir /home/mla_group_02/test_novel_solution/novel_outputs \
  --run_name simclr_resnet50_finetuned \
  --backbone resnet50 \
  --backbone_init imagenet \
  --val_fraction 0.1 \
  --log_interval 25 \
  --max_train_patches_per_slide 2048 \
  --max_val_patches_per_slide 1024

echo "Job terminato alle: $(date)"
