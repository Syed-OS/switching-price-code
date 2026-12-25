"""Figure 1 of the paper (Inverter: control, and error of the output voltage)  -> results/inverter.pdf

python make_figure.py"""
import shutil

import numpy as np

from experiments.common import RESULTS, best_times, load
from experiments.inverter_wave import error, period

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, BAND, INK, GREY = "#257de0", "#c3dbf7", "#191919", "#666666"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.edgecolor": GREY, "axes.linewidth": .6,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.labelcolor": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
if shutil.which("latex"):
    plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}"})


def main(N=16, M=32):
    pb = load("Inverter")
    t = np.linspace(0, pb.T, 6001)
    u = pb.ustar(t)
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.3, 2.0), gridspec_kw=dict(wspace=.34))
    ts, s0 = best_times("Inverter", N)
    ends = np.r_[0, ts, pb.T]
    for i in range(s0 == 0, len(ends) - 1, 2):
        a.fill_between(ends[i:i + 2], 0, 1, color="#d9d9d9", lw=0)
    a.plot(t, u, color=BLUE, lw=1.4)
    a.text(8.05, .47, "$u^*$")
    a.set(xlim=(0, pb.T), ylim=(0, 1.02), xlabel="$t$", yticks=[0, .5, 1])
    a.set_title(f"(a) control, $N={N}$ (grey: on)", fontsize=9, loc="left")
    ts, s0 = best_times("Inverter", M)
    on = t > pb.arc[0]
    th, P = u[on], period(pb, M, t[on])
    low = -th*(1 - th)**2*P**2/8 - P**2*th*(1 - th)*(2*th - 1)/24            # range of the wave with mean zero; sqrt(kappa) = 2
    b.fill_between(t[on], 200*low, 200*(low + th*(1 - th)*P**2/8), color=BAND, lw=0)
    b.plot(t, 100*error(pb, ts, s0, t), color=INK, lw=.8)
    b.set(xlim=pb.arc, ylim=(-2.2, 2.2), xlabel="$t$", yticks=[-2, 0, 2])
    b.set_title(f"(b) $100\\,(y-y_d)$ on the arc, $N={M}$", fontsize=9, loc="left")
    fig.savefig(RESULTS/"inverter.pdf", bbox_inches="tight", pad_inches=.03, metadata={"CreationDate": None})
    print("wrote", RESULTS/"inverter.pdf")


if __name__ == "__main__":
    main()
