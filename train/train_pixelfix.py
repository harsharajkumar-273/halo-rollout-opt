"""Halo launch wrapper: registers the "pixelfix" environment on every rank/Ray actor, then runs Halo's
environmental GRPO entrypoint (pattern from Halo's Custom Environments docs). From PixelFix (commit 80f976c).

Inside the Halo container, with this checkout importable (PYTHONPATH=/workspace:/opt/bench):
    torchrun --nproc_per_node=1 train/train_pixelfix.py configs/<config>.yaml

PIXELFIX_INSTALL_BROWSER=1 installs Playwright + Chromium first (pixelfix/browser_setup.py), before Ray starts,
so every actor in the container sees the browser and the public Halo image needs no rebuild.
"""
from pixelfix.browser_setup import ensure_browser

ensure_browser()

import pixelfix.halo_env  # noqa: F401,E402  (side effect: register_environment("pixelfix", ...))
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
