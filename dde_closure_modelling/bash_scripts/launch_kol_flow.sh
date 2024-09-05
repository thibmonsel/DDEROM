#!/bin/sh
#!/bin/sh
#SBATCH -J dde_exp
#SBATCH --gres=gpu:1
#SBATCH --partition=besteffort
#SBATCH --nodes=1
#SBATCH -t 7-0
#SBATCH --output=out%j.out            
#SBATCH --error=out%j.err           

python_filename="ns_dderom_dmd.py" # for ode/dde ROM or need to change to ns_dderom_dmd for CD ROM
directory_name_py="${python_filename%.py}"

echo "Will execute file : $python_filename"

if [ -z "$1" ]
then
    default_dir=meta_data/$directory_name_py/$now
else
    default_dir=meta_data/$1/$directory_name_py/$now
fi 

echo "Creating directory for experiment $default_dir"
mkdir -p $default_dir

export python_filename
export default_dir

python $python_filename --seed=$SEED --init_ts_length=$INIT_TS_LENGTH --patience=$PATIENCE --lr=$LR  --dataset=$DATASET --delays=$DELAYS
{
mv out${SLURM_JOB_ID}.out ${default_dir}/
mv out${SLURM_JOB_ID}.err ${default_dir}/
} || {
echo "Running locally"
}