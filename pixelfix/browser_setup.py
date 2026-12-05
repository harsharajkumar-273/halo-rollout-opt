"""Playwright 1.65.0 + Chromium at startup, so training and the benchmark run on Halo's PUBLIC 1.3.0 images
with no rebuild (the competition allows only patches applied without a restart or rebuild).

Opt-in with PIXELFIX_INSTALL_BROWSER=1 (deploy/whitehalo/*.sh set it). A no-op when the browser already works.
A file lock keeps concurrent ranks or processes in one container from installing twice. Mirrors PixelFix's
scripts/train_pixelfix.py (commit 80f976c).
"""
import os
import subprocess
import sys

PLAYWRIGHT = "playwright==1.65.0"  # the version every PixelFix number was graded with


def _browser_works() -> bool:
    probe = ("from playwright.sync_api import sync_playwright\n"
             "p = sync_playwright().start(); b = p.chromium.launch(); b.close(); p.stop()")
    return subprocess.run([sys.executable, "-c", probe], capture_output=True).returncode == 0


def ensure_browser() -> None:
    if os.environ.get("PIXELFIX_INSTALL_BROWSER") != "1":
        return
    import fcntl
    with open("/tmp/pixelfix_browser.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _browser_works():
            return
        print(f"pixelfix: installing {PLAYWRIGHT} and Chromium", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", PLAYWRIGHT], check=True)
        subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=True)
        if not _browser_works():
            raise RuntimeError("Chromium still does not launch after installing Playwright")
