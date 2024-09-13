#!/bin/sh
#SBATCH -J dde_exp
#SBATCH --gres=gpu:1
#SBATCH --partition=besteffort
#SBATCH --nodes=1
#SBATCH -t 7-0
#SBATCH --output=out%j.out
#SBATCH --error=out%j.err

set -x


# Get the directory of the current script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
echo "Script dir: ${SCRIPT_DIR}"

# These are default arguments for the experiments
SEED=642
PATIENCE=50
INIT_TS_LENGTH=40
DELAYS=1
DATASET=ks_rom
now=$(date +"%m_%d_%Y_%H:%M:%S")
DATA_SAVING_DIR="${SCRIPT_DIR}/../../dataset_folder"

#You must change these arguments depending on the number of modes 
# chosen for POD Garlerkin ROM KS and the closure term used ODE or DDE

MODEL=dde # dde,ode

# 4 modes
MODES=4 
LR=0.001 

# 8 modes
# MODES=8
# LR=0.01 

# 10 modes
# MODES=10
# LR=0.0005 

python_filename="dde_rom.py"
directory_name_py="${python_filename%.py}"

echo "Will execute file: ${python_filename}"

# Set the default directory
if [ -z "$1" ]; then
    default_dir="${SCRIPT_DIR}/../../meta_data/${directory_name_py}/${now}"
else
    default_dir="${SCRIPT_DIR}/../../meta_data/$1/${directory_name_py}/${now}"
fi 

echo "Creating directory for experiment: ${default_dir}"
mkdir -p "${default_dir}"

export python_filename
export default_dir

# Execute the Python script
python "${SCRIPT_DIR}/../${python_filename}" \
    --seed="${SEED}" \
    --init_ts_length="${INIT_TS_LENGTH}" \
    --patience="${PATIENCE}" \
    --lr="${LR}" \
    --dataset="${DATASET}" \
    --data_saving_path="${DATA_SAVING_DIR}" \
    --delays="${DELAYS}" \
    --n_modes="${MODES}" \
    --model="${MODEL}" \

# Move output files or handle local execution
if [ -n "${SLURM_JOB_ID}" ]; then
    # We're running on SLURM
    mv "out${SLURM_JOB_ID}.out" "${OUTPUT_PATH}/" || echo "Warning: Could not move output file"
    mv "out${SLURM_JOB_ID}.err" "${OUTPUT_PATH}/" || echo "Warning: Could not move error file"
    echo "Moved SLURM output files to ${OUTPUT_PATH}/"
else
    echo "Running locally (not in a SLURM job)"
fi
