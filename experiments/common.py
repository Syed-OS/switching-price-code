"""Shared by the programs in this folder: the five problems, files, parallel runs."""
import csv
import json
import multiprocessing as mp
import os
from functools import lru_cache
from pathlib import Path

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")             # small matrices: the programs run in parallel instead
import numpy as np

from switchlaw.problems import Fuller, Inverter
from switchlaw.rod import Flux, Modes, Temperature

RESULTS = Path(__file__).resolve().parent.parent/"results"
PROBLEMS = {c.name: c for c in (Modes, Flux, Temperature, Fuller, Inverter)}
NS = (8, 16, 32, 64, 128)
SEED = 20240607


@lru_cache(None)
def load(name):
    return PROBLEMS[name]()


def write_csv(name, header, rows):
    RESULTS.mkdir(exist_ok=True)
    text = lambda x: f"{x:.12g}" if isinstance(x, (float, np.floating)) else x
    with open(RESULTS/name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows([[text(x) for x in r] for r in rows])
    print("wrote", RESULTS/name)


def read_csv(name):
    with open(RESULTS/name, newline="") as f:
        return list(csv.DictReader(f))


def best_losses():
    """{(problem, N): smallest loss that was found}"""
    return {(r["problem"], int(r["N"])): float(r["loss"]) for r in read_csv("best.csv")}


def best_times(name, N):
    """Switching times and start value of the best control."""
    d = json.loads((RESULTS/"best_times.json").read_text())[f"{name} {N}"]
    return np.array(d["times"]), d["start"]


def parallel(f, tasks):
    """The results do not depend on the number of processes."""
    with mp.get_context("spawn").Pool(min(len(tasks), os.cpu_count() or 1)) as pool:
        return pool.starmap(f, tasks, chunksize=1)
