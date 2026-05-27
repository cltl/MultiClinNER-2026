#!/bin/bash
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --array=0-7
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/train_%a.out

set -e

# --- Variables ---------------------------------------
langs=(nl nl)
models=(xlmrb robbert)
lang=${langs[$SLURM_ARRAY_TASK_ID]}
model=${models[$SLURM_ARRAY_TASK_ID]}
cfgname="train_${lang}_${model}"
dataset="training_${lang}_150"

echo "Finetuning ${model} on ${dataset}"

hdir=$HOME/multi-clin-ai
cfg=$hdir/cfg/${cfgname}.yaml

data="data"

dataset_path="$TMPDIR"/"$data"/"$dataset"
tagset_path="$TMPDIR"/resources/tagset.json

# --- Setup -------------------------------------------
cd $TMPDIR

# Loading modules
module purge
module load 2025
module load Python/3.13.5-GCCcore-14.3.0
module load cuDNN/9.10.1.4-CUDA-12.8.0
# module list

# activate virtual environment
# python -m venv --system-site-packages $hdir/.venv
source $hdir/.venv/bin/activate
# pip install -r $hdir/requirements.txt

# --- Functions ---------------------------------------
copy_data() {
  datadir="$TMPDIR"/${data}
  if [ ! -d $datadir ]; then
    mkdir -p "$datadir"
  fi
  cp -r $hdir/${data}/${dataset} "$datadir"

  [ ! -d "$TMPDIR"/resources ] && mkdir -p "$TMPDIR"/resources
  cp $hdir/resources/tagset.json "$TMPDIR"/resources
}

run_exps() {
  srun python $hdir/src/main.py fit -c $cfg
}

copy_data
run_exps

# Copy logged metrics and checkpoints to HOME
cp -r "$TMPDIR"/wandb/* $hdir/wandb
cp -r "$TMPDIR"/multiCLINAI/* $hdir/multiCLINAI
