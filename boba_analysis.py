"""Analysis of the third-round revision experiments (run_revision3.ps1): BOBA (Bao, Wu & He, AISTATS 2024).
Safe to run while experiments are still going: cells whose run sequence is not finished are flagged and left out.

Outputs (analysis/revision3/):
  boba_cost.csv      per dataset / K / partition: clean macro-F1, attack recall and false-alarm rate (mean, s.d.), attack cost
                     (median [min..max] over seeds), and the main-study median and trimmed-mean costs on the same seeds
  boba_paired.csv    paired by seed: IID vs Dir(0.1), IID vs Dir(0.5), Dir(0.5) vs Dir(0.1); cheaper / equal / costlier,
                     mean difference, two-sided exact sign test
  boba_winners.csv   strategies that break BOBA at the minimum cost (number of seeds)
  bobasrv_clean.csv  clean performance of the BOBA variant whose subspace is fitted on the server updates only
"""
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
OUT = "analysis/revision3"
os.makedirs(OUT, exist_ok=True)
# folder, dataset, crit, K, max_mal, main-study folder for the comparison rules
RUNS = [("boba_edge", "Edge-IIoTset", "recall", 10, 5, "adaptive_out"),
        ("boba_cic", "CIC-IoT2023", "bd", 10, 5, "cic_adaptive"),
        ("boba_k20_edge", "Edge-IIoTset", "recall", 20, 10, None)]


def sign_p(k1, k2):
    n = k1 + k2
    if n == 0:
        return float("nan")
    k = min(k1, k2)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def fmt(v, cens):
    return f">{cens - 1}" if v >= cens else f"{v:g}"


def summ(v, cens):
    v = np.asarray(v, float)
    return f"{fmt(np.median(v), cens)} [{fmt(v.min(), cens)}..{fmt(v.max(), cens)}]" if len(v) else "–"


def costs(folder, crit, max_mal, drop=0.10, floor=0.8):
    rp, bp = f"{folder}/adaptive_results.csv", f"{folder}/adaptive_baselines.csv"
    if not (os.path.exists(rp) and os.path.exists(bp)):
        return pd.DataFrame()
    r, b = pd.read_csv(rp), pd.read_csv(bp)
    r["det"] = (r.attack_recall + 1 - r.false_alarm) / 2 if crit == "bd" else r.attack_recall
    nstrat = r.strategy.nunique()
    rows = []
    for (s, p, a), g in r.groupby(["seed", "partition", "aggregator"]):
        bb = b[(b.seed == s) & (b.partition == p) & (b.aggregator == a)]
        if bb.empty:
            continue
        bb = bb.iloc[0]
        base_bd = (bb.attack_recall + 1 - bb.false_alarm) / 2 if crit == "bd" else 0.0
        broke = (g.det < (base_bd - drop if crit == "bd" else floor)) | (g.macro_f1 < bb.macro_f1 - drop)
        if broke.any():
            c, done = int(g.malicious[broke].min()), True
            win = sorted(g[broke & (g.malicious == c)].strategy)
        else:
            last = g[g.malicious == g.malicious.max()]
            done = g.malicious.max() == max_mal and len(last) >= nstrat
            c, win = max_mal + 1, []
        rows.append(dict(seed=s, partition=p, aggregator=a, cost=c, complete=done, winners=" ".join(win)))
    return pd.DataFrame(rows)


cost_rows, pair_rows, win_rows = [], [], []
for folder, ds, crit, K, M, main in RUNS:
    C = costs(folder, crit, M)
    if C.empty:
        continue
    C = C[C.complete]
    b = pd.read_csv(f"{folder}/adaptive_baselines.csv")
    # main-study costs per seed, from the same file as Table 3 (cost_any = either criterion)
    ref = (pd.read_csv(f"{main}/adaptive_cost_per_seed.csv").rename(columns={"cost_any": "cost"})
           if main else pd.DataFrame())
    for p in ["iid", "dir0.5", "dir0.1"]:
        c = C[C.partition == p]
        bb = b[(b.partition == p) & b.seed.isin(c.seed)]
        if c.empty:
            continue
        row = dict(dataset=ds, K=K, partition=p, n_seeds=len(c),
                   clean_f1=f"{bb.macro_f1.mean():.3f} ± {bb.macro_f1.std():.3f}",
                   clean_recall=round(bb.attack_recall.mean(), 3), clean_false_alarm=round(bb.false_alarm.mean(), 3),
                   clean_f1_min=round(bb.macro_f1.min(), 3), clean_f1_max=round(bb.macro_f1.max(), 3),
                   cost=summ(c.cost, M + 1), cost_median=float(np.median(c.cost)), cost_fraction=float(np.median(c.cost)) / K)
        for a in ["median", "trimmed"]:
            if not ref.empty:
                rr = ref[(ref.partition == p) & (ref.aggregator == a) & ref.seed.isin(c.seed)]
                row[f"{a}_same_seeds"] = summ(rr.cost, 6)
        cost_rows.append(row)
        for w in c.winners:
            for s_ in w.split():
                win_rows.append(dict(dataset=ds, K=K, partition=p, strategy=s_))
    for a_, b_ in [("iid", "dir0.1"), ("iid", "dir0.5"), ("dir0.5", "dir0.1")]:
        x = C[C.partition == a_].set_index("seed").cost
        y = C[C.partition == b_].set_index("seed").cost
        s = x.index.intersection(y.index)
        if len(s) == 0:
            continue
        dlt = (x[s] - y[s]).values           # > 0: the second partition is cheaper
        pair_rows.append(dict(dataset=ds, K=K, comparison=f"{a_} vs {b_}", n=len(s), mean_diff=round(dlt.mean(), 2),
                              second_cheaper=int((dlt > 0).sum()), equal=int((dlt == 0).sum()),
                              second_costlier=int((dlt < 0).sum()), p=sign_p(int((dlt > 0).sum()), int((dlt < 0).sum()))))

pd.DataFrame(cost_rows).to_csv(f"{OUT}/boba_cost.csv", index=False)
pd.DataFrame(pair_rows).to_csv(f"{OUT}/boba_paired.csv", index=False)
W = pd.DataFrame(win_rows)
if len(W):
    W.groupby(["dataset", "K", "partition", "strategy"]).size().rename("seeds").reset_index().to_csv(
        f"{OUT}/boba_winners.csv", index=False)
srv = []
for folder, ds in [("bobasrv_edge", "Edge-IIoTset"), ("bobasrv_cic", "CIC-IoT2023")]:
    f = f"{folder}/adaptive_baselines.csv"
    if os.path.exists(f):
        for p, g in pd.read_csv(f).groupby("partition"):
            srv.append(dict(dataset=ds, partition=p, n_seeds=len(g), clean_f1=f"{g.macro_f1.mean():.3f} ± {g.macro_f1.std():.3f}",
                            clean_recall=round(g.attack_recall.mean(), 3), clean_false_alarm=round(g.false_alarm.mean(), 3)))
pd.DataFrame(srv).to_csv(f"{OUT}/bobasrv_clean.csv", index=False)
pd.set_option("display.width", 250)
for n in ["boba_cost", "boba_paired", "bobasrv_clean"]:
    if os.path.getsize(f"{OUT}/{n}.csv") > 2:
        print(f"\n== {n}"); print(pd.read_csv(f"{OUT}/{n}.csv").to_string(index=False))
