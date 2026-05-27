#!/bin/bash
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --array=0-4
#SBATCH --time=01:00:00
#SBATCH --output=logs/predict_%a.out

set -e

# --- Variables ---------------------------------------
hdir=$HOME/multi-clin-ai

cfgs=("nl_robbert" "nl_xlmrb" "nl+synth_medroberta" "all_xlmrb" "nl_medroberta")
runids=("bgje219e" "6d28fd5l" "b1j4mqqd" "nufeoxwt" "0ebtt95m")
maxtokens=(100 150 150 150 150)
cfg="${hdir}/cfg/predict_${cfgs[$SLURM_ARRAY_TASK_ID]}.yaml"
runid=${runids[$SLURM_ARRAY_TASK_ID]}
maxtoken=${maxtokens[$SLURM_ARRAY_TASK_ID]}

data="data"
dataset="testing_nl_${maxtoken}"
ckpts="multiCLINAI/${runid}/checkpoints"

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
source $hdir/.venv/bin/activate

# --- Functions ---------------------------------------
copy_data() {
  datadir="$TMPDIR"/${data}
  if [ ! -d $datadir ]; then
    mkdir -p "$datadir"
  fi
  ckptdir="$TMPDIR"/${ckpts}
  if [ ! -d $ckptdir ]; then
    mkdir -p "$ckptdir"
  fi
  cp -r $hdir/${data}/${dataset} "$datadir"
  cp $hdir/${ckpts}/last.ckpt "$ckptdir"

  [ ! -d "$TMPDIR"/resources ] && mkdir -p "$TMPDIR"/resources
  cp $hdir/resources/tagset.json "$TMPDIR"/resources
}

run_exps() {
  srun python $hdir/src/predict.py predict -c $cfg
}

copy_data
run_exps

# Copy predictions to HOME
cp "$TMPDIR"/multiCLINAI/${runid}/predictions.* $hdir/multiCLINAI/$runid
