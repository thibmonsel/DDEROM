#!/bin/sh
#!/bin/sh
#SBATCH -J dde_exp
#SBATCH --gres=gpu:1
#SBATCH --partition=besteffort
#SBATCH --nodes=1
#SBATCH -t 7-0
#SBATCH --output=out%j.out            
#SBATCH --error=out%j.err           


SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
echo "Script dir: $SCRIPT_DIR"


python_filename="kol_dderom_dmd.py" # for ode/dde ROM you to put kol_dderom_dmd or need to change to kol_cdrom_dmd for CD ROM
directory_name_py="${python_filename%.py}"

echo "Will execute file : $python_filename"

if [ -z "$1" ]
then
    default_dir=$SCRIPT_DIR/../../meta_data/$directory_name_py/$now
else
    default_dir=$SCRIPT_DIR/../../meta_data/$1/$directory_name_py/$now
fi 


echo "Creating directory for experiment $default_dir"
mkdir -p $default_dir

export python_filename
export default_dir

python "${SCRIPT_DIR}/../${python_filename}" --seed=$SEED --init_ts_length=$INIT_TS_LENGTH --patience=$PATIENCE --lr=$LR  --dataset=$DATASET --delays=$DELAYS --data_saving_path=$DATA_SAVING_DIR 
{
mv out${SLURM_JOB_ID}.out ${default_dir}/
mv out${SLURM_JOB_ID}.err ${default_dir}/
} || {
echo "Running locally"
}