"""SO-101: one photo + one instruction -> simulation twin -> synthetic data -> fine-tuned policy."""

import os

# Headless rendering by default; must be set before mujoco is imported.
if os.name != "nt":
    os.environ.setdefault("MUJOCO_GL", "egl")
