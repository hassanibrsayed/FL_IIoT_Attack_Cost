"""Supplementary Fig. S1 for the revision: static label-flip vs adaptive cost under the same (either) criterion."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PARTS = ["iid", "dir0.5", "dir0.1"]; PLAB = {"iid": "IID", "dir0.5": "Dir(0.5)", "dir0.1": "Dir(0.1)"}
AGGS = ["fedavg", "median", "trimmed"]; ALAB = {"fedavg": "FedAvg", "median": "Median", "trimmed": "Trimmed mean"}
COL = {"fedavg": "#C0504D", "median": "#4F81BD", "trimmed": "#9BBB59"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
sb = pd.read_csv("poc_full2/fl_break_points_per_seed.csv"); sb = sb[sb.attack == "labelflip"]
sb = sb.assign(any=np.minimum(sb.break_recall.astype(float), sb.break_f1.astype(float)))
ad = pd.read_csv("adaptive_out/adaptive_cost_per_seed.csv")
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, a in zip(axs, AGGS):
    x = np.arange(len(PARTS))
    s = [np.median(sb[(sb.partition == p) & (sb.aggregator == a)]["any"]) for p in PARTS]
    d = [np.median(ad[(ad.partition == p) & (ad.aggregator == a)].cost_any.astype(float).clip(upper=6)) for p in PARTS]
    ax.bar(x - 0.19, s, 0.36, color="#B7B7B7", label="Static label-flip")
    ax.bar(x + 0.19, d, 0.36, color=COL[a], label="Adaptive")
    ax.set_xticks(x); ax.set_xticklabels([PLAB[p] for p in PARTS]); ax.set_title(ALAB[a], fontsize=9)
    ax.set_ylim(0, 5.6); ax.set_yticks(range(0, 6))
axs[0].set_ylabel("Attack cost (clients of 10)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig("paper/fig_static_vs_adaptive_any.png"); plt.close(fig)
print("saved")
