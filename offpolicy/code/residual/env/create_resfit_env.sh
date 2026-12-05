#!/bin/bash
# Create the learner env /scratch/mganapa3/envs/resfit (Phase 2). Existing envs (octo, libero) are not touched.
# Versions: torchrl 0.9.2 = the pin in the reference repo README.md:34. It was uploaded 2025-07-17, before torch 2.8.0
# (2025-08-06), so its C++ extension is built against torch 2.7.x -> torch 2.7.1 / torchvision 0.22.1 (CUDA 12.6 wheels).
# numpy < 2: arrays are pickled to/from the libero env (numpy 1.22, Py 3.8); numpy-2 pickles reference numpy._core.
# hydra-core/omegaconf: imported by the repo config files; wandb: imported by checkpoint.py (runs disabled);
# tabulate/psutil/pyyaml: helper.py; pytest: tests.
# usage: bash create_resfit_env.sh > create_resfit_env.log 2>&1   (idempotent: re-running resumes a partial env)
set -eo pipefail
ENV=/scratch/mganapa3/envs/resfit
source /scratch/mganapa3/setup_log/env.sh
if [ ! -x $ENV/bin/python ]; then
  echo "[env] conda create $ENV ($(date))"
  conda create -y -p $ENV python=3.10 pip
fi
conda activate $ENV
python --version
echo "[env] torch ($(date))"
pip install --no-input torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
echo "[env] rest ($(date))"
pip install --no-input "numpy<2" tensordict==0.9.1 torchrl==0.9.2 hydra-core omegaconf tabulate psutil pyyaml wandb pytest einops  # einops: min_vit.py (imported via q_agent.py -> encoder.py)
echo "[env] check ($(date))"
python -c "
import torch, torchrl, tensordict, numpy, hydra, omegaconf
from torch.func import functional_call, stack_module_state, vmap
from torchrl.data import LazyTensorStorage, TensorDictPrioritizedReplayBuffer
import torchrl._torchrl  # C++ extension (segment trees for the prioritized sampler)
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.version.cuda, '| torchrl', torchrl.__version__,
      '| tensordict', tensordict.__version__, '| numpy', numpy.__version__, '| hydra', hydra.__version__)"
pip freeze > /scratch/mganapa3/octo_libero/residual/env/pip_freeze_resfit.txt
echo "[env] DONE ($(date))"
