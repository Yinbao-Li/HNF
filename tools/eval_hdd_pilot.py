#!/usr/bin/env python3
"""Shim → hdd/tools/eval_hdd_pilot.py"""
import runpy
from pathlib import Path

runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "hdd/tools/eval_hdd_pilot.py"),
    run_name="__main__",
)
