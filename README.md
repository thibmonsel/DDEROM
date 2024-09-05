# DDEROM
Reduced Order Modelling with Neural DDE

## Installing 

```bash
git clone ...
```

After cloning the repository, you'll need to initialize and update the submodules : 

```bash
git submodule init
git submodule update
```

## Datasets

*Generating the datasets will take a couple dozen minutes !*

- To generate the KS system dataset :

```bash 
python data_generator.py --dataset_saving_path=DATASET_SAVE_DIR --dataset=ks_rom
```

where `DATASET_SAVE_DIR` needs to be specified.

- To generate the Kolmogorov flow data :

```bash
python data_generator.py --dataset_saving_path=DATASET_SAVE_DIR --dataset=kolmogorov
```

where `DATASET_SAVE_DIR` needs to be specified.

- Alternatively you may launch the bash script : 

```bash
bash launch_generate_data.sh
```

