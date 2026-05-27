#!/bin/bash
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --array=0-1
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/tune_xlmrl_%a.out

set -e

# --- Variables ---------------------------------------
langs=(nl all)
models=(xlmrl xlmrl)
lang=${langs[$SLURM_ARRAY_TASK_ID]}
model=${models[$SLURM_ARRAY_TASK_ID]}
cfgname="fit_${lang}_${model}"
dataset="fitting_${lang}_150"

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

lrs=(1e-5 2e-6 5e-6)
run_exps() {
  srun python $hdir/src/main.py fit -c $cfg --model.learning_rate=${lrs[0]} --trainer.logger.name="${cfgname}_bs=16=${lrs[0]}"
  srun python $hdir/src/main.py fit -c $cfg --model.learning_rate=${lrs[1]} --trainer.logger.name="${cfgname}_bs=16=${lrs[1]}"
  srun python $hdir/src/main.py fit -c $cfg --model.learning_rate=${lrs[2]} --trainer.logger.name="${cfgname}_bs=16=${lrs[2]}"
}

copy_data
run_exps

# Copy logged metrics and checkpoints to HOME
cp -r "$TMPDIR"/wandb/* $hdir/wandb
