#!/bin/sh

DATASET_SAVE_DIR="dataset_folder"
mkdir -p $DATASET_SAVE_DIR

# Generate KS system dataset
python ../data_generation/data_generator.py --dataset_saving_path=$DATASET_SAVE_DIR --dataset=ks_rom

# Generate Kolmogorov flow dataset
python ../data_generation/data_generator.py --dataset_saving_path=$DATASET_SAVE_DIR --dataset=kolmogorov