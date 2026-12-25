"""Computes all files in results/ again, then the tables and the figure.

python run_all.py"""
import subprocess
import sys
import time

# best comes first: the other programs use its results
for module in ("best", "exhaustive", "rules", "rounding_ties", "finer_grids", "global_minima", "rule_factor", "rule_ends", "end_exponent", "inverter_wave"):
    t0 = time.time()
    print(f"--- {module}", flush=True)
    subprocess.run([sys.executable, "-m", f"experiments.{module}"], check=True)
    print(f"--- {module}: {time.time() - t0:.0f} s", flush=True)
subprocess.run([sys.executable, "make_tables.py"], check=True)
subprocess.run([sys.executable, "make_figure.py"], check=True)
