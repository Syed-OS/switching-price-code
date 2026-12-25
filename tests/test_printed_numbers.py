"""The numbers in the tables of the paper and of its supplement agree with the files in results/, up to rounding."""
import re

import pytest

from experiments.common import NS, load, read_csv

TABLE_1 = """
Modes        1.074 1.104 1.059 1.030 1.015  1.068 1.016  1.02 1.02
Flux         1.094 1.051 1.027 1.014 1.008  1.071 1.016  1.02 1.01
Temperature  0.779 0.856 0.906 0.935 0.953  1.143 1.059  1.06 1.04
Fuller       2.712 1.869 1.452 1.241 1.131  1.170 1.054  1.45 4.47
Inverter     2.005 1.484 1.270 1.155 1.088  1.252 1.064  1.23 1.28"""
RULE = """
Modes        1.517 1.154 1.068 1.033 1.016
Flux         1.361 1.155 1.071 1.033 1.016
Temperature  1.393 1.242 1.143 1.090 1.059
Fuller       2.489 1.503 1.170 1.114 1.054
Inverter     1.796 1.425 1.252 1.123 1.064"""
SUM_UP = """
Modes        1.43 1.55 1.31 1.33 1.38
Flux         1.09 1.15 1.20 1.19 1.21
Temperature  1.15 1.13 1.10 1.08 1.07
Fuller       3.1e2 1.2e3 4.7e3 1.7e4 6.5e4
Inverter     5.15 7.57 12.1 23.3 26.0"""
SUM_UP_HALVED = """
Fuller       52.0 38.6 2.3e2 6.7e2 4.5e3
Inverter     4.23 4.58 12.4 24.0 39.7"""
BOUNDED = """
Modes        1.03 1.04 1.02 1.01 1.02
Flux         1.04 1.03 1.02 1.01 1.01
Temperature  1.11 1.08 1.06 1.05 1.04
Fuller       1.18 1.09 1.45 1.39 4.47
Inverter     1.33 1.24 1.23 1.23 1.28"""
BOUNDED_MEDIAN = """
Modes        1.67 1.74 1.83 1.84 1.83
Flux         1.31 1.48 1.62 1.80 2.19
Temperature  1.14 1.10 1.07 1.06 1.05
Fuller       7.93 9.85 130 1940 2.5e4
Inverter     1.63 1.56 2.82 7.41 15.5"""
GLOBAL = """
16   15 0.9091 0.8499 0.8393 0.8358 0.8344
32   31 0.9840 0.9321 0.9187 0.9143 0.9145
64   63 1.0291 0.9735 0.9610 0.9568 0.9566
128 127 1.0510 0.9965 0.9823 0.9775 0.9781"""
RELAXED = """
Modes        0.029  0.719 5.01798225e-3  0.1917
Flux         0.058  0.777 7.351417441e-3 0.1555
Temperature  0.0002 0.803 1.818118e-2    0.1363
Fuller       2.715195 4.715195 0.382008773863 0.767703899
Inverter     2.063 12 0.160417195541 3.4305"""         # the bang arcs after the eighth one have the total length 5e-5


def close(printed, value):
    """Is `printed` (a string) the value rounded to its last digit?"""
    m = re.fullmatch(r"(\d+)\.?(\d*)(?:e(-?\d+))?", printed)
    return abs(float(printed) - value) <= .505*10.**(int(m[3] or 0) - len(m[2]))


def lines(text):
    return [line.split() for line in text.strip().splitlines()]


def losses(method, column="loss/best"):
    return {(r["problem"], int(r["N"])): float(r[column]) for r in read_csv("rules.csv") if r["method"] == method}


def test_table_1():
    ratio = {(r["problem"], int(r["N"])): float(r["ratio"]) for r in read_csv("best.csv")}
    rule, bounded = losses("placement rule"), losses("rounding with a bound")
    for p, *row in lines(TABLE_1):
        values = [ratio[p, N] for N in NS] + [d[p, N] for d in (rule, bounded) for N in (32, 128)]
        assert all(map(close, row, values)), (p, row, values)
    assert close("0.976", ratio["Temperature", 512])


@pytest.mark.parametrize("text, method", [(RULE, "placement rule"), (SUM_UP, "sum-up rounding"),
                                          (SUM_UP_HALVED, "sum-up rounding, halved ends"), (BOUNDED, "rounding with a bound")])
def test_tables_of_the_rules(text, method):
    d = losses(method)
    for p, *row in lines(text):
        assert all(close(a, d[p, N]) for a, N in zip(row, NS, strict=True)), (p, row, [d[p, N] for N in NS])


def test_rounding_on_the_best_grid_and_on_a_typical_grid():
    """The statements on rounding in Section 8."""
    d, rule = losses("rounding with a bound", "median/best"), losses("placement rule")
    for p, *row in lines(BOUNDED_MEDIAN):
        assert all(close(a, d[p, N]) for a, N in zip(row, NS, strict=True)), (p, row, [d[p, N] for N in NS])
        assert all((d[p, N] > rule[p, N]) == (p != "Temperature") for N in NS[1:])
    best = losses("rounding with a bound")
    up_to = {"Modes": 64, "Flux": 128, "Temperature": 128, "Fuller": 16, "Inverter": 32}
    assert all((best[p, N] < rule[p, N]) == (N <= up_to[p]) for p, N in rule)
    for method in ("sum-up rounding", "sum-up rounding, halved ends"):
        assert all(best[k] < f for k, f in losses(method).items())


def test_random_choices_among_the_minimizers():
    r = {int(r["N"]): (float(r["smallest"]), float(r["largest"])) for r in read_csv("rounding_ties.csv")}
    for N, a, b in ((8, "1.16", "1.18"), (32, "1.34", "1.45"), (64, "1.19", "1.65"), (128, "3.7", "10.5")):
        assert close(a, r[N][0]) and close(b, r[N][1])


def test_rounding_on_finer_grids():
    r = {(x["problem"], x["N"], x["cells of the grid"]): float(x["loss/best"]) for x in read_csv("finer_grids.csv")}
    assert all(close(a, r["Fuller", "128", n]) for a, n in (("4.47", "12800"), ("130", "15000"), ("60", "20000"), ("50", "25600")))


def test_exponent_at_the_ends_of_the_arc():
    r = read_csv("end_exponent.csv")
    assert len(r) == 4 and all(abs(float(x["p"]) - float(x["1 - a"])) < .006 for x in r)


def test_global_minima():
    for (N, n, *row), r in zip(lines(GLOBAL), read_csv("global_minima.csv"), strict=True):
        assert (N, n) == (r["N"], r["n"]) == (r["N"], r["switches, 48 points"]) and r["n"] == r["switches, 96 points"]
        names = [f"ratio, {p} points" for p in (24, 48, 96)] + ["extrapolated", "local optimization"]
        assert all(close(a, float(r[k])) for a, k in zip(row, names, strict=True)), (row, r)


def test_exhaustive_search_agrees():
    r = read_csv("exhaustive.csv")
    assert len(r) == 20 and all(x["agrees"] == "True" for x in r)
    assert [(x["problem"], x["N"]) for x in r if x["switches used"] != x["N"]] == [("Flux", "6")]


def test_factor_and_figure():
    limit = read_csv("rule_factor.csv")[-1]
    assert limit["N"] == "limit" and close("2.92", float(limit["without step 3"]))
    q = [float(r["mean"]) for r in read_csv("inverter_wave.csv")]
    assert close("1.12", q[0]) and close("1.04", q[1])


def test_rule_at_an_end():
    r = read_csv("rule_ends.csv")
    assert [x["pulses"] for x in r] == ["32", "128", "512"] and all(x["cells with a pulse that did not fit"] == "1" for x in r)
    assert all(close(a, float(x["loss / law"])) for a, x in zip(("1.50", "1.13", "1.03"), r))


@pytest.mark.parametrize("row", lines(RELAXED), ids=lambda r: r[0])
def test_relaxed_solutions(row):
    pb = load(row[0])
    values = [*pb.arc, pb.Vstar, pb.density.Z]
    assert all(map(close, row[1:], values)), (row, values)
