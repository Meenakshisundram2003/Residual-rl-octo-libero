# source this in every new shell / job before `conda activate`
# NOTE: `module load mamba/latest` resets CONDA_PKGS_DIRS to ~/.conda/pkgs, so the exports must come AFTER it.
module load mamba/latest >/dev/null 2>&1
eval "$(conda shell.bash hook)"
export PIP_CACHE_DIR=/scratch/$USER/cache/pip
export XDG_CACHE_HOME=/scratch/$USER/cache
export HF_HOME=/scratch/$USER/hf
export CONDA_PKGS_DIRS=/scratch/$USER/cache/conda-pkgs
