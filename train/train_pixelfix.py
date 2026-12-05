"""Halo launch wrapper: registers the "pixelfix" environment on every rank/Ray actor, then runs Halo's
environmental GRPO entrypoint (pattern from Halo's Custom Environments docs).

Inside the Halo container, with pixelfix importable (PYTHONPATH=/opt/pixelfix):
    torchrun --nproc_per_node=N /opt/pixelfix/scripts/train_pixelfix.py /opt/pixelfix/configs/<config>.yaml
"""
import pixelfix.halo_env  # noqa: F401  (side effect: register_environment("pixelfix", ...))
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
