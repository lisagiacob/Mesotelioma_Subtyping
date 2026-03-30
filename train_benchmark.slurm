#!/bin/bash
#SBATCH --job-name=resnet_train
#SBATCH --output=resnet_training_%j.log
#SBATCH --error=resnet_training_%j.err
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00

# Attivazione ambiente
source ~/venv/mlapp/bin/activate

# Esecuzione script 
python train_benchmark.py