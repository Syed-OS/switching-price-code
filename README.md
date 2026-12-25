# Switching price code

Programs and computed data for the paper *The Exact Price of Finitely Many Switches in Optimal Control* by Syed Mahir Ahamed.

A control that may only take the values 0 and 1, with at most N switches, costs more than the best control with values in [0,1].
The paper shows that this loss is asymptotically Z^(2a+1) / (2 N^(2a)), where the order a and the constant Z follow from the relaxed
problem. This repository searches for the best on–off controls in five test problems, compares their loss with the formula, and tests a
simple rule that places the switches without optimization.

## Start

Python 3.12 or newer (the stored results were computed with 3.13).

```
pip install -r requirements.txt
python make_tables.py          # prints all tables from the stored results
python make_figure.py          # draws Figure 1 -> results/inverter.pdf
python -m pytest               # all checks, less than a minute
python run_all.py              # computes all results again, about 15 minutes on 4 cores
```

## Which program gives which number

"S" means the supplement of the paper.

| In the paper | Program | File in `results/` |
|---|---|---|
| Table 1, ratio of the loss to the prediction | `python -m experiments.best` | `best.csv`, switching times in `best_times.json` |
| Table 1 and Section S3, placement rule and rounding methods | `python -m experiments.rules` | `rules.csv` |
| Figure 1 | `python make_figure.py` | `inverter.pdf` |
| Caption of Figure 1 (12 % and 4 %) | `python -m experiments.inverter_wave` | `inverter_wave.csv` |
| Section 7 and S3, factor 2.92 | `python -m experiments.rule_factor` | `rule_factor.csv` |
| Section S1, exponent p = 1 - a at the ends of the arc | `python -m experiments.end_exponent` | `end_exponent.csv` |
| Section S1, example `u* = 1 - 0.9 t^4` | `python -m experiments.rule_ends` | `rule_ends.csv` |
| Section 8 and S3, global minima | `python -m experiments.global_minima` | `global_minima.csv` |
| Section S3, exhaustive search for N = 3, ..., 6 | `python -m experiments.exhaustive` | `exhaustive.csv` |
| Section S3, ties in the rounding method | `python -m experiments.rounding_ties` | `rounding_ties.csv` |
| Section S3, rounding on finer grids | `python -m experiments.finer_grids` | `finer_grids.csv` |
| Section S2, data of the relaxed solutions | `python make_tables.py` | `tables.md` (all tables as text) |

`rules`, `rounding_ties`, `finer_grids`, `inverter_wave` and the figure use the output of `best`.

## Folders

* `switchlaw/` – the library: the formula and the density of the switches (`law.py`), the placement rule (`place.py`), Newton's method for
  the switching times (`refine.py`), rounding methods (`rounding.py`), and the test problems: Fuller's problem and an inverter with a filter
  (`problems.py`, `tracking.py`), and three problems with a heated rod (`rod.py`).
* `experiments/` – one program for each result, see the table above.
* `results/` – the stored results.
* `tests/` – checks. `test_printed_numbers.py` compares (typed copies of) the numbers printed in the paper with the stored results. The four files
  `test_independent_*.py` compute some of these numbers again with separate programs that use only the data printed in the
  supplement (except `test_rounding_ties`, which tests `switchlaw/rounding.py`).

## Example

```python
from switchlaw import newton, placement_rule
from switchlaw.problems import DoubleIntegrator

pb = DoubleIntegrator()                        # x'' = v, cost 1/2 int (1+t) (x - x*)^2 dt, u* = .3 + .4 t
ts, s0 = placement_rule(pb, 32)                # switching times, and the value before the first switch
print(pb.law(32))                              # predicted loss
print(pb.cost(ts, s0)[0])                      # loss of the rule
print(newton(pb.cost, ts, s0, pb.T)[1])        # loss after optimizing the switching times
```

For another problem write a class with the attributes listed at the top of `switchlaw/problems.py`.

## Remarks

* The best losses are upper bounds for the true minimum. For 3 ≤ N ≤ 6 they agree with an exhaustive search on a time grid that is followed by Newton's method.
* The results do not depend on the number of processes. With other versions of the libraries the last digits can change.
* `make_figure.py` uses LaTeX if it is installed; otherwise the fonts differ.

## License

MIT, see `LICENSE`. If you use the code, please cite the paper (`CITATION.cff`).
