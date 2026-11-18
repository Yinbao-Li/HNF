#!/usr/bin/env python3
"""Shim → hdd/tools/train_huygens_degradation_diffusion.py"""
import runpy
from pathlib import Path

runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "hdd/tools/train_huygens_degradation_diffusion.py"),
    run_name="__main__",
)
