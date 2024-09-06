#!/bin/sh
set -x

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
echo "Script dir: $SCRIPT_DIR"

# These are default arguments for the experiments
# You must refer to which model you wish to train ode and dde unless 
# launching CD ROM related scripts (i.e. launch_cd_rom.sh, launch_cd_dmd.sh)
SEED=642
MODEL=ode # dde,ode
MODES=2
DELAYS=1
DATASET=kolmogorov/grid_32   # ks_rom, kolmogorov/grid_32
now=$(date +"%m_%d_%Y_%H:%M:%S")
DATA_SAVING_DIR="${SCRIPT_DIR}/../../dataset_folder"

# This is the default configuration for POD Garlerkin ROM KS 
PATIENCE=50
INIT_TS_LENGTH=40
LR=0.001 # 4 modes
# LR=0.01 # 8 modes
# LR=0.0005 # 10 modes

# This is the default configuration for DMD ROM KS 
PATIENCE=30
INIT_TS_LENGTH=20
LR=0.001

# This is the default configuration for DMD Kolmogorov flow 
PATIENCE=10
INIT_TS_LENGTH=50
LR=0.005

export SEED
export MODEL
export MODES
export DELAYS
export PATIENCE
export INIT_TS_LENGTH
export LR
export DATASET
export now
export DATA_SAVING_DIR

# If one a GPU cluster change bash to sbatch

# Launch original CD ROM model with POD Garlerkin for KS
# bash "${SCRIPT_DIR}/launch_cd_rom.sh" "$1"
# Launch modified CD ROM model with DMD for KS
# bash "${SCRIPT_DIR}/launch_cd_dmd.sh" "$1"
# Launch DDE ROM model with POD Garlerkin for KS
# bash "${SCRIPT_DIR}/launch_dde_rom.sh" "$1" 
# Launch DDE ROM model with DMD for KS
# bash "${SCRIPT_DIR}/launch_dde_dmd.sh" "$1" 
# Launch ODE /DDE ROM or CD ROM model with DMD for Kolmogorov flow
bash "${SCRIPT_DIR}/launch_kol_flow.sh" "$1"