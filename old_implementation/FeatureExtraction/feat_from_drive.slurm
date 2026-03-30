#!/bin/bash
#SBATCH -J feat_rclone
#SBATCH -p cpu_sapphire_ext
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 5-00:00:00
#SBATCH -o feat_rclone.%j.out
#SBATCH -e feat_rclone.%j.err
set -euo pipefail

module load rclone 2>/dev/null || true
source "$HOME/venv/mlapp/bin/activate"
export PYTHONUNBUFFERED=1

# <<< AGGIUNGI QUESTE 2 RIGHE >>>
WORKDIR="$HOME/2025-machine-learning-in-applications-project-mla-2025-fp02"
cd "$WORKDIR"
export PYTHONPATH="$WORKDIR:$PYTHONPATH"

REMOTE_ROOT="gdrive:ML_in_app/patches"
SCR="${SLURM_TMPDIR:-/tmp}/featjob_${SLURM_JOB_ID}"
ROOT_SCR="$SCR/patches"
OUT_SCR="$SCR/out"
OUT_HOME="$HOME/tmp_features"

mkdir -p "$ROOT_SCR" "$OUT_SCR" "$OUT_HOME"

echo "[INFO] Nodo: $(hostname)"
echo "[INFO] Scarico patches su scratch..."
rclone copy "$REMOTE_ROOT" "$ROOT_SCR" \
  -P --transfers 4 --checkers 8 \
  --retries 8 --low-level-retries 20 \
  --tpslimit 6 --tpslimit-burst 12 \
  --create-empty-src-dirs

if [ -z "$(find "$ROOT_SCR" -mindepth 2 -maxdepth 2 -type d | head -n1)" ]; then
  echo "[ERROR] sorgente vuota su scratch ($ROOT_SCR)"; exit 2; fi

echo "[INFO] CWD = $(pwd)"
echo "[INFO] PYTHONPATH = $PYTHONPATH"

python -u -m FeatureExtraction.featureex \
  --root "$ROOT_SCR" \
  --out_dir "$OUT_SCR" \
  --batch_size 128 \
  --num_workers 2 \
  --cpu

echo "[INFO] Copio .h5 in HOME"
rsync -ah --info=progress2 "$OUT_SCR/" "$OUT_HOME/"
echo "[DONE]"