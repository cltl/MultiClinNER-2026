#!/bin/bash
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --output=logs/predict_batch1_xlmrb.out

set -e

# --- Variables ---------------------------------------
hdir=$HOME/multi-clin-ai
cfg=$hdir/cfg/predict_all_xlmrb_batch1.yaml

data="data"
dataset="testing_batch1_nl_xlm-roberta-base"
runid="nufeoxwt"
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
cp "$TMPDIR"/multiCLINAI/${runid}/predictions*.tsv $hdir/multiCLINAI/$runid
