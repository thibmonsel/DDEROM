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

SAVED_DDEROM_PATH="${SCRIPT_DIR}/../../titanic/meta_data/4_modes_50_patience"
SAVED_ODEROM_PATH="${SCRIPT_DIR}/../../titanic/meta_data/4_modes_50_patience_ode"
SAVED_CDROM_PATH="${SCRIPT_DIR}/../../titanic/meta_data/4_modes_50_patience"

DATASET_SAVE_DIR="${SCRIPT_DIR}/../../../data" #"${SCRIPT_DIR}/../../dataset_folder"
OUTPUT_PATH="${SCRIPT_DIR}/../../images"
DATASET="ks_rom"
DELAYS="1"
MODES="4" # 4, 8, 10

mkdir -p $OUTPUT_PATH

# GET MSE for KS System
# python "${SCRIPT_DIR}/../ks_results_processing/ks_compute_mse_pod.py" \
#     --saved_dderom_path="${SAVED_DDEROM_PATH}" \
#     --saved_cdrom_path="${SAVED_CDROM_PATH}" \
#     --saved_oderom_path="${SAVED_ODEROM_PATH}" \
#     --data_saving_path="${DATASET_SAVE_DIR}" \
#     --dataset="${DATASET}" \
#     --delays="${DELAYS}" \
#     --nb_modes="${MODES}"

# Plot visualization of ODE-ROM and DDE-ROM and CD-ROM
python "${SCRIPT_DIR}/../ks_results_processing/ks_display_pod_combined.py" \
    --saved_dderom_path="${SAVED_DDEROM_PATH}" \
    --saved_cdrom_path="${SAVED_CDROM_PATH}" \
    --saved_oderom_path="${SAVED_ODEROM_PATH}" \
    --data_saving_path="${DATASET_SAVE_DIR}" \
    --dataset="${DATASET}" \
    --delays="${DELAYS}" \
    --output_path="${OUTPUT_PATH}" \
    --nb_modes="${MODES}"
exit 1

# Plot visualization of CD-ROM and DDE-ROM
python "${SCRIPT_DIR}/../ks_results_processing/ks_display_pod.py" \
    --saved_dderom_path="${SAVED_DDEROM_PATH}" \
    --saved_cdrom_path="${SAVED_CDROM_PATH}" \
    --data_saving_path="${DATASET_SAVE_DIR}" \
    --dataset="${DATASET}" \
    --delays="${DELAYS}" \
    --output_path="${OUTPUT_PATH}" \
    --nb_modes="${MODES}"

# Plot visualization of ODE-ROM and DDE-ROM
python "${SCRIPT_DIR}/../ks_results_processing/ks_display_pod_2.py" \
    --saved_dderom_path="${SAVED_DDEROM_PATH}" \
    --saved_oderom_path="${SAVED_ODEROM_PATH}" \
    --data_saving_path="${DATASET_SAVE_DIR}" \
    --dataset="${DATASET}" \
    --delays="${DELAYS}" \
    --output_path="${OUTPUT_PATH}" \
    --nb_modes="${MODES}"


# Move output files or handle local execution
if [ -n "${SLURM_JOB_ID}" ]; then
    # We're running on SLURM
    mv "out${SLURM_JOB_ID}.out" "${OUTPUT_PATH}/" || echo "Warning: Could not move output file"
    mv "out${SLURM_JOB_ID}.err" "${OUTPUT_PATH}/" || echo "Warning: Could not move error file"
    echo "Moved SLURM output files to ${OUTPUT_PATH}/"
else
    echo "Running locally (not in a SLURM job)"
fi
