"""[OURS, clips] LIBERO worker that records what the policy camera sees.  Runs the REAL residual/<this file name> --serve
worker unchanged; only a subclass of its ResidualLiberoEnv copies last_raw_obs["agentview_image"] after every reset/step (the
same 256x256 rot180 image _query sends to Octo). Nothing extra is rendered, so the policy input is exactly the evaluation's.
At the end of an episode the frames are written to $RESFIT_CLIP_DIR/scene<init_idx>.npz BEFORE the step reply is sent."""
import importlib.util
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # residual/
sys.path.insert(0, ROOT)
NAME = os.path.basename(__file__)
spec = importlib.util.spec_from_file_location("real_" + NAME[:-3], os.path.join(ROOT, NAME))
real = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = real
spec.loader.exec_module(real)
Base = real.ResidualLiberoEnv


class RecordingEnv(Base):
    def _grab(self):
        self.frames.append(real.to_policy_image(self.last_raw_obs["agentview_image"]).copy())

    def reset(self, init_idx):
        out = super().reset(init_idx)
        self.frames = []
        self._grab()
        return out

    def step(self, residual=None):
        out = super().step(residual)
        self._grab()
        if self.done:
            d = os.environ["RESFIT_CLIP_DIR"]
            os.makedirs(d, exist_ok=True)
            p = os.path.join(d, "scene%d.npz" % self.init_idx)
            np.savez(p + ".tmp.npz", frames=np.stack(self.frames), success=out[4]["success"], steps=out[4]["steps"])
            os.replace(p + ".tmp.npz", p)
        return out


real.ResidualLiberoEnv = RecordingEnv  # run_serve() looks the class up in this module at call time
if __name__ == "__main__":
    real.main()
