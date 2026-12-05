#!/bin/bash
# Build YOUR OWN Octo + LIBERO environments on Sol under /scratch/$USER, reproducing the teammate's
# SETUP_LOG.md recipe exactly (same commits, versions and fixes). Safe to re-run: finished steps are skipped
# or are no-ops.
#
# Run on a GPU compute node (not the login node), e.g.
#   interactive -p public -q public -G a100:1 -c 8 --mem=32G -t 0-03:00
#   bash /scratch/$USER/residual_rl/setup_sol.sh 2>&1 | tee /scratch/$USER/setup_log/setup_$(date +%m%d_%H%M).log
set -eo pipefail
ME=/scratch/$USER
step() { echo; echo "=================== $* ($(date +%H:%M:%S))"; }

step "0. folders + env.sh (keeps conda/pip/HF caches on scratch, not in your 100 GB home)"
mkdir -p $ME/setup_log $ME/envs $ME/cache/pip $ME/cache/conda-pkgs $ME/cache/jax_compilation_cache $ME/hf $ME/libero_config
cat > $ME/setup_log/env.sh <<'EOS'
# source this in every new shell / job before `conda activate`
# NOTE: `module load mamba/latest` resets CONDA_PKGS_DIRS to ~/.conda/pkgs, so the exports must come AFTER it.
module load mamba/latest >/dev/null 2>&1
eval "$(conda shell.bash hook)"
export PIP_CACHE_DIR=/scratch/$USER/cache/pip
export XDG_CACHE_HOME=/scratch/$USER/cache
export HF_HOME=/scratch/$USER/hf
export CONDA_PKGS_DIRS=/scratch/$USER/cache/conda-pkgs
EOS
source $ME/setup_log/env.sh
# Octo hard-codes ~/.jax_compilation_cache -> keep it on scratch
if [ ! -e ~/.jax_compilation_cache ]; then ln -s $ME/cache/jax_compilation_cache ~/.jax_compilation_cache; fi
nvidia-smi --query-gpu=name --format=csv,noheader || echo "WARNING: no GPU visible - run this on a GPU node"

# ------------------------------------------------------------------ OCTO env (python 3.10, JAX)
step "1. octo env: create"
[ -d $ME/envs/octo ] || mamba create -y -p $ME/envs/octo python=3.10
conda activate $ME/envs/octo

step "2. octo: clone at commit 241fb35 + pip install"
[ -d $ME/octo ] || git clone https://github.com/octo-models/octo.git $ME/octo
cd $ME/octo && git checkout -q 241fb3514b7c40957a86d869fecb7c7fc353f540
pip install -e .
pip install -r requirements.txt

step "3. octo: JAX 0.4.20 with CUDA 12"
pip install --upgrade "jax[cuda12_pip]==0.4.20" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

step "4. octo: fixes from SETUP_LOG (cuDNN 8.9, scipy, protobuf/transformers/wandb pins)"
mamba install -y -p $ME/envs/octo -c conda-forge -c nvidia "cudnn=8.9"
pip install "scipy<1.13" "tensorflow-metadata==1.14.0" "transformers==4.40.2" "wandb==0.17.9" "protobuf==3.20.3"
pip check || echo "(pip check warnings above - see SETUP_LOG; continuing)"
# without this, Octo's first conv dies with CUDNN_STATUS_EXECUTION_FAILED on Sol's A100s
conda env config vars set -p $ME/envs/octo XLA_FLAGS=--xla_gpu_autotune_level=0
conda deactivate && conda activate $ME/envs/octo

step "5. octo: verify"
python -c "import jax; print('jax devices:', jax.devices())"
python -c "import optax, flax, octo, jax, tensorflow as tf, transformers; from octo.model.octo_model import OctoModel; print('octo imports OK | jax', jax.__version__, '| tf', tf.__version__, '| transformers', transformers.__version__)"
echo "XLA_FLAGS=$XLA_FLAGS"
conda deactivate

# ------------------------------------------------------------------ LIBERO env (python 3.8, MuJoCo)
step "6. libero env: create"
[ -d $ME/envs/libero ] || mamba create -y -p $ME/envs/libero python=3.8.13
conda activate $ME/envs/libero

step "7. libero: clone at commit 8f1084e + requirements + torch 1.11 (cu113) + editable install"
[ -d $ME/LIBERO ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git $ME/LIBERO
cd $ME/LIBERO && git checkout -q 8f1084e3132a39270c3a13ebe37270a43ece2a01
pip install -r requirements.txt
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -e .

step "8. libero: env vars (headless EGL rendering, own config dir so ~/.libero is not used)"
conda env config vars set -p $ME/envs/libero MUJOCO_GL=egl LIBERO_CONFIG_PATH=$ME/libero_config
conda deactivate && conda activate $ME/envs/libero

step "9. libero: first import (answers N to the dataset-path prompt) + verify"
echo N | python -c "from libero.libero import benchmark, get_libero_path; print(); print('bddl_files ->', get_libero_path('bddl_files'))"
python -c "import torch, numpy, robosuite, mujoco; print('torch', torch.__version__, '| numpy', numpy.__version__, '| robosuite', robosuite.__version__, '| mujoco', mujoco.__version__)"
python -c "from libero.libero import benchmark; s=benchmark.get_benchmark_dict()['libero_spatial'](); [print(i, s.get_task(i).language) for i in range(10)]"
conda deactivate

step "DONE. Expected: jax devices [cuda(id=0)]; jax 0.4.20, tf 2.15.0, transformers 4.40.2; torch 1.11.0+cu113, robosuite 1.4.0, mujoco 3.2.3; task 4 = top drawer, task 9 = on the wooden cabinet"
