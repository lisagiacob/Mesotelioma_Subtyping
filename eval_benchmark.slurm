#!/bin/bash
#SBATCH --job-name=resnet_eval
#SBATCH --output=resnet_eval_%j.log
#SBATCH --error=resnet_eval_%j.err
#SBATCH --partition=gpu_a40
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00

source ~/venv/mlapp/bin/activate
sed -i 's/\r$//' eval_benchmark.py
python eval_benchmark.py