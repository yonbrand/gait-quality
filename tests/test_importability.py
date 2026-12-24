"""What a plain `import` of the inference path is allowed to require.

Two things these guard, both of which bite outside a developer checkout:

  * ``models`` is reached from ``gait_quality.weights``, so building a model
    must not drag in the analysis and plotting stack. It used to, through a
    deferred ``from utils import set_seed`` inside ``weight_init``.

  * ``utils`` forced ``TkAgg`` at import, so importing it failed outright
    wherever Tk is unavailable -- CI, containers, cluster nodes, a Python
    built without _tkinter -- even for work that never draws a figure.

Each test runs in a subprocess, because what is being checked is what a fresh
interpreter ends up with in sys.modules.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

HEAVY = ("matplotlib", "seaborn", "sklearn", "pingouin")


def run(code, **env_overrides):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, env=env, cwd=REPO_ROOT)


def test_building_a_model_does_not_import_the_plotting_stack():
    done = run(f"""
import sys
import torch.nn as nn
from models import weight_init

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(4, 4)

weight_init(Tiny())
heavy = [name for name in {HEAVY!r} if name in sys.modules]
assert not heavy, heavy
assert "utils" not in sys.modules
""")
    assert done.returncode == 0, done.stderr


def test_a_missing_tk_does_not_break_importing_utils():
    done = run("""
import sys
sys.modules["tkinter"] = None          # as if the interpreter had no _tkinter
import utils
import matplotlib
assert matplotlib.get_backend().lower() == "agg", matplotlib.get_backend()
""", MPLBACKEND=None)
    assert done.returncode == 0, done.stderr


def test_mplbackend_is_left_alone():
    done = run("""
import utils
import matplotlib
assert matplotlib.get_backend().lower() == "agg", matplotlib.get_backend()
""", MPLBACKEND="Agg")
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="DISPLAY only decides the backend on X11/Wayland")
def test_no_display_means_no_tkagg():
    done = run("""
import utils
import matplotlib
assert matplotlib.get_backend().lower() == "agg", matplotlib.get_backend()
""", MPLBACKEND=None, DISPLAY=None, WAYLAND_DISPLAY=None)
    assert done.returncode == 0, done.stderr
