#!/bin/sh


SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
echo "Script dir: $SCRIPT_DIR"
DATASET_SAVE_DIR="$SCRIPT_DIR/../../dataset_folder"
echo "Saving dataset to $DATASET_SAVE_DIR"
mkdir -p $DATASET_SAVE_DIR

# Install jax-cfd
# python3 -c "from $SCRIPT_DIR/../data_generation/data_generator.py import setup_jax_cfd; setup_jax_cfd()"

# Generate KS system dataset
python $SCRIPT_DIR/../data_generation/data_generator.py --dataset_saving_path=$DATASET_SAVE_DIR --dataset=ks_rom

# Generate Kolmogorov flow dataset
python $SCRIPT_DIR/../data_generation/data_generator.py --dataset_saving_path=$DATASET_SAVE_DIR --dataset=kolmogorov