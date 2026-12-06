# Notice

**Code by the authors.** Unless a file says otherwise, the code and data in this repository were written for the EEE 598
course project by Meenakshisundram Ganapathi Subramanian and Abhinav Viswanathan. [TODO: both authors choose the licence
for their own code, for example MIT. Until then, treat it as available for academic, non-commercial use.]

**ResFiT-derived code (non-commercial).** Files under `offpolicy/code/residual/resfit_port/` and the code that derives from them
come from the ResFiT reference implementation, "Residual Off-Policy RL for Finetuning Behavior Cloning Policies"
(arXiv 2509.19301, https://github.com/amazon-far/residual-offpolicy-rl, commit 66262b06a0caf159fb001504949b7b48ccda5f64),
released under **CC BY-NC 4.0**. Copied files keep their original headers (Amazon CC BY-NC 4.0; `utils.py` Facebook MIT;
`rb_transforms.py` Meta MIT), modified copies carry a notice, and the licence text and third-party notices are in
`offpolicy/code/residual/resfit_port/LICENSE` and `THIRD-PARTY`. This code is for non-commercial use only.

**PPO residual code.** Written by Abhinav Viswanathan; the recipe follows the ResiP approach for residual policies on a frozen base
policy. [TODO Abhinav: say whether any file in `ppo/code/` derives from the ResiP reference code, and if so add its licence here.]

**Dependencies not redistributed.** Octo, LIBERO, robosuite, MuJoCo, JAX and PyTorch are used under their own licences and are
not included here. The fine-tuned Octo weights are derived from the Octo-Small release and the LIBERO-Spatial demonstrations.
