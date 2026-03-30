#!/bin/bash
#SBATCH --job-name=meso_patches
#SBATCH --partition=cpu_sapphire*   # CPU, 120h, NVMe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=23:59:00
#SBATCH --output=/home/mla_group_02/meso_clam_outputs/slurm_%j.out
#SBATCH --error=/home/mla_group_02/meso_clam_outputs/slurm_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s328373@studenti.polito.it

# --------- SETUP --------- #

module purge


module load anaconda/3                 # <-- o il modulo corretto sul tuo cluster
# conda activate meso-clam             # <-- oppure: source activate <env>
source ~/venv/mlapp/bin/activate
# source activate meso-clam              # adatta al nome del tuo env

DATASET_DIR="${HOME}/Dataset"
OUTPUT_ROOT="${HOME}/meso_clam_outputs_new"
PATCHES_DIR="${OUTPUT_ROOT}/data/meso_patches"
PRESET=meso.csv

echo "Running on $(hostname)"
echo "PWD: $(pwd)"

echo "===> create masks patches + stitch"

python create_patches_fp.py \
  --source "${DATASET_DIR}" \
  --save_dir "${PATCHES_DIR}" \
  --patch_size 256 \
  --seg \
  --preset "${PRESET}" \
  --patch \
  --stitch

echo "===> Patching finished"