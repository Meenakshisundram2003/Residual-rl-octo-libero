# Notice

**Code by the authors.** Unless a file says otherwise, the code and data in this repository were written for the EEE 598
course project by Meenakshisundram Ganapathi Subramanian and Abhinav Viswanathan and are released under the MIT licence (`LICENSE`).
The two exceptions below keep their own terms: the ResFiT-derived files are non-commercial, and the ResiP-derived code keeps the
ResiP copyright notice.

**ResFiT-derived code (non-commercial).** Files under `offpolicy/code/residual/resfit_port/` and the code that derives from them
come from the ResFiT reference implementation, "Residual Off-Policy RL for Finetuning Behavior Cloning Policies"
(arXiv 2509.19301, https://github.com/amazon-far/residual-offpolicy-rl, commit 66262b06a0caf159fb001504949b7b48ccda5f64),
released under **CC BY-NC 4.0**. Copied files keep their original headers (Amazon CC BY-NC 4.0; `utils.py` Facebook MIT;
`rb_transforms.py` Meta MIT), modified copies carry a notice, and the licence text and third-party notices are in
`offpolicy/code/residual/resfit_port/LICENSE` and `THIRD-PARTY`. This code is for non-commercial use only.

**ResiP-derived code (MIT).** The PPO residual recipe and the code in `ppo/` are derived from the ResiP reference implementation,
"From Imitation to Refinement: Residual RL for Precise Assembly" (arXiv 2407.16677, https://github.com/ankile/robust-rearrangement),
released under the **MIT licence**. [TODO: copy that repository's LICENSE file to `ppo/LICENSE-ResiP`, which the MIT licence requires
when its code is reused, and confirm with Abhinav which files in `ppo/code/` derive from it.]

**Dependencies not redistributed.** Octo, LIBERO, robosuite, MuJoCo, JAX and PyTorch are used under their own licences and are
not included here. The fine-tuned Octo weights are derived from the Octo-Small release and the LIBERO-Spatial demonstrations.
