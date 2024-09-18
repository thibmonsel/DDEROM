#!/bin/bash

#SBATCH -J dde_exp
#SBATCH --gres=gpu:1
#SBATCH --partition=besteffort
#SBATCH --nodes=1
#SBATCH -t 7-0
#SBATCH --output=out%j.out
#SBATCH --error=out%j.err

# Get the directory of the current script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
echo "Script dir: ${SCRIPT_DIR}"

SAVED_CDROM_PATH="${SCRIPT_DIR}/../../margaret/meta_data/cdrom_kol"
SAVED_DDEROM_PATH="${SCRIPT_DIR}/../../titanic/meta_data/kol_32_2_1_delays"
SAVED_ODEROM_PATH="${SCRIPT_DIR}/../../titanic/meta_data/kol_32_2_2_delays_ode"
DATASET_SAVE_DIR="${SCRIPT_DIR}/../../../data" #"${SCRIPT_DIR}/../../dataset_folder"
OUTPUT_PATH="${SCRIPT_DIR}/../../images"
DATASET="kolmogorov_32_2" #"kolmogorov/grid_32"
DELAYS="1"

mkdir -p "${OUTPUT_PATH}"

# GET MSE for Kolmogorov flow
# python "${SCRIPT_DIR}/../kol_results_processing/kol_compute_mse.py" \
#     --saved_dderom_path="${SAVED_DDEROM_PATH}" \
#     --saved_oderom_path="${SAVED_ODEROM_PATH}" \
#     --saved_cdrom_path="${SAVED_CDROM_PATH}" \
#     --data_saving_path="${DATASET_SAVE_DIR}" \
#     --dataset="${DATASET}" \
#     --delays="${DELAYS}"

python "${SCRIPT_DIR}/../kol_results_processing/kol_display_dmd_combined.py" \
    --saved_dderom_path="${SAVED_DDEROM_PATH}" \
    --saved_cdrom_path="${SAVED_CDROM_PATH}" \
    --saved_oderom_path="${SAVED_ODEROM_PATH}" \
    --data_saving_path="${DATASET_SAVE_DIR}" \
    --dataset="${DATASET}" \
    --delays="${DELAYS}" \
    --output_path="${OUTPUT_PATH}"
exit 1 

python "${SCRIPT_DIR}/../kol_results_processing/kol_display_dmd.py" \
    --saved_dderom_path="${SAVED_DDEROM_PATH}" \
    --saved_oderom_path="${SAVED_ODEROM_PATH}" \
    --data_saving_path="${DATASET_SAVE_DIR}" \
    --dataset="${DATASET}" \
    --delays="${DELAYS}" \
    --output_path="${OUTPUT_PATH}"

# Move output files or handle local execution
if [ -n "${SLURM_JOB_ID}" ]; then
    # We're running on SLURM
    mv "out${SLURM_JOB_ID}.out" "${OUTPUT_PATH}/" || echo "Warning: Could not move output file"
    mv "out${SLURM_JOB_ID}.err" "${OUTPUT_PATH}/" || echo "Warning: Could not move error file"
    echo "Moved SLURM output files to ${OUTPUT_PATH}/"
else
    echo "Running locally (not in a SLURM job)"
fi
