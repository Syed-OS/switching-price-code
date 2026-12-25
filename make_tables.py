"""Prints the tables of the paper and of its supplement from the files in results/ and writes them to results/tables.md.

python make_tables.py"""
from experiments.common import NS, PROBLEMS, RESULTS, load, read_csv

ORDER = {"Modes": "1", "Flux": "3/4", "Temperature": "1/4", "Fuller": "2", "Inverter": "2"}


def digits(x):
    return f"{x:.2f}" if x < 100 else f"{x:.0f}"


def table(title, head, rows):
    out = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|"*len(head)]
    return "\n".join(out + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def tables():
    ratio = {(r["problem"], int(r["N"])): float(r["ratio"]) for r in read_csv("best.csv")}
    rules = {(r["method"], r["problem"], int(r["N"])): float(r["loss/best"]) for r in read_csv("rules.csv")}
    rule, bounded, sum_up, halved = "placement rule", "rounding with a bound", "sum-up rounding", "sum-up rounding, halved ends"
    head = ["problem", *(f"N={N}" for N in NS)]
    yield table("Table 1: best loss divided by the prediction; losses of the two rules divided by the best loss",
                ["problem", "order", *(f"N={N}" for N in NS), "rule, 32", "rule, 128", "rounding on the best grid, 32", "128"],
                [[p, ORDER[p], *(f"{ratio[p, N]:.3f}" for N in NS), *(f"{rules[rule, p, N]:.3f}" for N in (32, 128)),
                  *(digits(rules[bounded, p, N]) for N in (32, 128))] for p in PROBLEMS])
    yield f"Temperature, N = 512: {ratio['Temperature', 512]:.3f}\n"
    yield table("Section S2: singular arc, relaxed cost and Z", ["problem", "arc", "J(u*)", "Z"],
                [[p, "({:.4f}, {:.4f})".format(*load(p).arc), f"{load(p).Vstar:.12g}", f"{load(p).density.Z:.6f}"] for p in PROBLEMS])
    yield table("Section S3: placement rule, loss divided by the best loss", head,
                [[p, *(f"{rules[rule, p, N]:.3f}" for N in NS)] for p in PROBLEMS])
    yield table("Section S3: sum-up rounding, loss divided by the best loss", head,
                [[p, *(digits(rules[sum_up, p, N]) for N in NS)] for p in PROBLEMS]
                + [[p + ", halved ends", *(digits(rules[halved, p, N]) for N in NS)] for p in ("Fuller", "Inverter")])
    median = {(r["problem"], int(r["N"])): float(r["median/best"]) for r in read_csv("rules.csv") if r["method"] == bounded}
    yield table("Section S3: rounding with a bound on the number of switches, loss divided by the best loss, for the best grid "
                "(and the median over the grids with at least 4N cells)", head,
                [[p, *(f"{digits(rules[bounded, p, N])} ({digits(median[p, N])})" for N in NS)] for p in PROBLEMS])
    yield table("Section S3: the same for Fuller's problem with random choices among the minimizers", ["N", "smallest", "largest"],
                [[r["N"], digits(float(r["smallest"])), digits(float(r["largest"]))] for r in read_csv("rounding_ties.csv")])
    yield table("Section S3: exhaustive search for small N", ["problem", "N", "grid times", "best loss", "switches used", "loss of the multistart"],
                [[r["problem"], r["N"], r["grid times"], r["after Newton's method"], r["switches used"], r["loss of the multistart"]]
                 for r in read_csv("exhaustive.csv")])
    yield table("Section S3: global minima, loss divided by the prediction for n switches", ["N", "n", "24", "48", "96", "extrapolated", "local optimization"],
                [[r["N"], r["n"], *(f"{float(r[k]):.4f}" for k in ("ratio, 24 points", "ratio, 48 points", "ratio, 96 points", "extrapolated",
                                                                   "local optimization"))] for r in read_csv("global_minima.csv")])
    yield table("Section S3: the placement rule without and with step 3, loss divided by the prediction (x'' = u, u* = .3 + .4 t)",
                ["N", "without step 3", "with step 3"],
                [[r["N"], f"{float(r['without step 3']):.4f}", f"{float(r['with step 3']):.4f}"] for r in read_csv("rule_factor.csv")])
    yield table("Section S1: the placement rule for x'' = u, u* = 1 - .9 t^4, loss divided by the prediction",
                ["pulses", "N", "cells with a pulse that did not fit", "loss / law"],
                [[r["pulses"], r["N"], r["cells with a pulse that did not fit"], f"{float(r['loss / law']):.4f}"] for r in read_csv("rule_ends.csv")])
    yield table("Figure 1: oscillation of the output error divided by the prediction", ["N", "median", "mean"],
                [[r["N"], f"{float(r['observed/predicted, median']):.3f}", f"{float(r['mean']):.3f}"] for r in read_csv("inverter_wave.csv")])


if __name__ == "__main__":
    text = "\n".join(tables())
    print(text)
    (RESULTS/"tables.md").write_text(text)
