"""Locations used by the flow. Override with environment variables if your layout differs.

ICCAD_DATA  the unpacked ICCAD'25 Problem C package (ASAP7/, ICCAD25_testcases/, openRoad_eval_script/)
SLP_RUNS    where CTS / sizer runs write their outputs (one folder per design)
OPENROAD    the OpenROAD binary (the MLCAD'25 contest build inside the Docker image)
"""
import os
import os.path as osp

ROOT = osp.abspath(osp.join(osp.dirname(osp.abspath(__file__)), ".."))
DATA = os.environ.get("ICCAD_DATA", osp.join(ROOT, "data"))
RUNS = os.environ.get("SLP_RUNS", osp.join(ROOT, "runs"))
CONFIG = osp.join(ROOT, "config")
TCL = osp.join(ROOT, "src", "tcl")
OPENROAD = os.environ.get("OPENROAD", "/app/MLCAD25-Contest-Scripts-Benchmarks/OpenROAD/build/src/openroad")
