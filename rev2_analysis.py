"""Analysis of the second-round revision experiments (run_revision2.ps1). Safe to run while experiments are still going:
cells whose run sequence is not finished are reported as incomplete and left out.

Outputs (analysis/revision2/):
  curves.csv            clean macro-F1 (mean and s.d. over seeds) after selected rounds, per dataset / partition / rule
  matched_quality.csv   clean macro-F1 and attack cost for IID trained 1, 2, 3, 5 and 30 rounds, Dir(0.1) trained 30 and 60 rounds
  matched_paired.csv    paired by seed: IID at the round count whose clean F1 is closest to Dir(0.1)@30, versus Dir(0.1)@30
  longer_paired.csv     paired by seed: Dir(0.1)@60 versus Dir(0.1)@30 (same partitions), and versus IID@30
  k20.csv / k20_paired.csv   K = 20 federation: cost as clients and as fraction of K; IID versus Dir(0.1) per seed
"""
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
OUT = "analysis/revision2"
os.makedirs(OUT, exist_ok=True)
DATASETS = {"edge": ("Edge-IIoTset", "recall", "adaptive_out"), "cic": ("CIC-IoT2023", "bd", "cic_adaptive")}
AGGS = ["median", "trimmed"]


def sign_p(k1, k2):
    n = k1 + k2
    if n == 0:
        return float("nan")
    k = min(k1, k2)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def fmt(v, cens):
    return f">{cens - 1}" if v >= cens else f"{v:g}"


def costs(folder, crit, max_mal, drop=0.10, floor=0.8):
    """Per-seed cost from the raw runs. Returns DataFrame seed, partition, aggregator, cost, complete, base_f1."""
    rp, bp = f"{folder}/adaptive_results.csv", f"{folder}/adaptive_baselines.csv"
    if not (os.path.exists(rp) and os.path.exists(bp)):
        return pd.DataFrame()
    r = pd.read_csv(rp)
    b = pd.read_csv(bp)
    r["det"] = (r.attack_recall + 1 - r.false_alarm) / 2 if crit == "bd" else r.attack_recall
    nstrat = r.strategy.nunique()
    rows = []
    for (s, p, a), g in r.groupby(["seed", "partition", "aggregator"]):
        bb = b[(b.seed == s) & (b.partition == p) & (b.aggregator == a)]
        if bb.empty:
            continue
        bb = bb.iloc[0]
        base_bd = (bb.attack_recall + 1 - bb.false_alarm) / 2 if crit == "bd" else 0.0
        det_bad = g.det < (base_bd - drop if crit == "bd" else floor)
        broke = det_bad | (g.macro_f1 < bb.macro_f1 - drop)
        if broke.any():
            c, done = int(g.malicious[broke].min()), True
        else:
            last = g[g.malicious == g.malicious.max()]
            done = g.malicious.max() == max_mal and len(last) >= nstrat
            c = max_mal + 1
        rows.append(dict(seed=s, partition=p, aggregator=a, cost=c, complete=done, base_f1=bb.macro_f1))
    return pd.DataFrame(rows)


def summ(v, cens):
    v = np.asarray(v, float)
    return f"{fmt(np.median(v), cens)} [{fmt(v.min(), cens)}..{fmt(v.max(), cens)}]" if len(v) else "–"


# ---------------------------------------------------------------- 1. convergence curves
cur = []
for key, (ds, crit, _) in DATASETS.items():
    f = f"curve_{key}/curve.csv"
    if not os.path.exists(f):
        continue
    c = pd.read_csv(f)
    for (p, a, rd), g in c.groupby(["partition", "aggregator", "round"]):
        if rd in (1, 2, 3, 5, 10, 20, 30, 40, 60, 80, 100):
            cur.append(dict(dataset=ds, partition=p, aggregator=a, round=rd, n_seeds=len(g),
                            f1_mean=round(g.macro_f1.mean(), 3), f1_sd=round(g.macro_f1.std(), 3)))
pd.DataFrame(cur).to_csv(f"{OUT}/curves.csv", index=False)

# ---------------------------------------------------------------- 2. matched quality
mq, mp, lp = [], [], []
for key, (ds, crit, orig) in DATASETS.items():
    o = pd.read_csv(f"{orig}/adaptive_cost_per_seed.csv")
    o["cost"] = o.cost_any.astype(float).clip(upper=6)
    if key == "edge":
        sr = pd.read_csv("poc_full2/fl_results.csv")
        ob = pd.concat([sr[(sr.attack == "labelflip") & (sr.malicious == 0)][["seed", "partition", "aggregator", "macro_f1"]],
                        pd.read_csv(f"{orig}/adaptive_baselines.csv")[["seed", "partition", "aggregator", "macro_f1"]]])
    else:
        ob = pd.read_csv(f"{orig}/adaptive_baselines.csv")[["seed", "partition", "aggregator", "macro_f1"]]
    o = o.merge(ob.rename(columns={"macro_f1": "base_f1"}), on=["seed", "partition", "aggregator"])
    settings = {}
    for rr in (1, 2, 3, 5):
        d = costs(f"qm_iid_r{rr}_{key}", crit, 5)
        if len(d):
            settings[f"IID, {rr} rounds"] = d[(d.partition == "iid") & d.complete]
    settings["IID, 30 rounds"] = o[o.partition == "iid"]
    settings["Dir(0.1), 30 rounds"] = o[o.partition == "dir0.1"]
    d = costs(f"qm_dir01_r60_{key}", crit, 5)
    if len(d):
        settings["Dir(0.1), 60 rounds"] = d[(d.partition == "dir0.1") & d.complete]
    for name, d in settings.items():
        for a in AGGS:
            g = d[d.aggregator == a]
            if len(g):
                mq.append(dict(dataset=ds, setting=name, aggregator=a, n_seeds=len(g),
                               clean_f1=f"{g.base_f1.mean():.3f} ± {g.base_f1.std():.3f}" if len(g) > 1 else f"{g.base_f1.mean():.3f}",
                               clean_f1_mean=g.base_f1.mean(), cost=summ(g.cost, 6), cost_median=np.median(g.cost)))
    # paired: IID at the round count closest in clean F1 to Dir(0.1)@30, versus Dir(0.1)@30
    for a in AGGS:
        tgt = settings["Dir(0.1), 30 rounds"]
        tgt = tgt[tgt.aggregator == a].set_index("seed")
        best, gap = None, 9
        for rr in (1, 2, 3, 5):
            nm = f"IID, {rr} rounds"
            if nm in settings:
                g = settings[nm][settings[nm].aggregator == a]
                if len(g) and abs(g.base_f1.mean() - tgt.base_f1.mean()) < gap:
                    best, gap = nm, abs(g.base_f1.mean() - tgt.base_f1.mean())
        for nm in [n for n in settings if n.startswith("IID") and n != "IID, 30 rounds"]:
            g = settings[nm][settings[nm].aggregator == a].set_index("seed")
            idx = g.index.intersection(tgt.index)
            if not len(idx):
                continue
            dd = (g.cost[idx] - tgt.cost[idx]).to_numpy(float)
            mp.append(dict(dataset=ds, aggregator=a, comparison=f"{nm} vs Dir(0.1), 30 rounds", closest_in_f1=(nm == best),
                           n=len(idx), iid_clean_f1=round(g.base_f1[idx].mean(), 3), dir_clean_f1=round(tgt.base_f1[idx].mean(), 3),
                           iid_cost=summ(g.cost[idx], 6), dir_cost=summ(tgt.cost[idx], 6), mean_diff=round(dd.mean(), 2),
                           dir_cheaper=int((dd > 0).sum()), equal=int((dd == 0).sum()), dir_costlier=int((dd < 0).sum()),
                           p=sign_p(int((dd > 0).sum()), int((dd < 0).sum()))))
        if "Dir(0.1), 60 rounds" in settings:
            g = settings["Dir(0.1), 60 rounds"]
            g = g[g.aggregator == a].set_index("seed")
            for ref_name in ("Dir(0.1), 30 rounds", "IID, 30 rounds"):
                ref = settings[ref_name]
                ref = ref[ref.aggregator == a].set_index("seed")
                idx = g.index.intersection(ref.index)
                if not len(idx):
                    continue
                dd = (ref.cost[idx] - g.cost[idx]).to_numpy(float)
                lp.append(dict(dataset=ds, aggregator=a, comparison=f"{ref_name} vs Dir(0.1), 60 rounds", n=len(idx),
                               ref_clean_f1=round(ref.base_f1[idx].mean(), 3), long_clean_f1=round(g.base_f1[idx].mean(), 3),
                               ref_cost=summ(ref.cost[idx], 6), long_cost=summ(g.cost[idx], 6), mean_diff=round(dd.mean(), 2),
                               long_cheaper=int((dd > 0).sum()), equal=int((dd == 0).sum()), long_costlier=int((dd < 0).sum()),
                               p=sign_p(int((dd > 0).sum()), int((dd < 0).sum()))))
pd.DataFrame(mq).to_csv(f"{OUT}/matched_quality.csv", index=False)
pd.DataFrame(mp).to_csv(f"{OUT}/matched_paired.csv", index=False)
pd.DataFrame(lp).to_csv(f"{OUT}/longer_paired.csv", index=False)

# ---------------------------------------------------------------- 3. K = 20
k = costs("k20_cic", "bd", 10)
kr, kp = [], []
if len(k):
    kc = k[k.complete]
    for (p, a), g in kc.groupby(["partition", "aggregator"]):
        kr.append(dict(partition=p, aggregator=a, n_seeds=len(g), clean_f1=round(g.base_f1.mean(), 3),
                       cost_clients=summ(g.cost, 11), cost_fraction=f"{np.median(g.cost) / 20:.2f}",
                       incomplete_seeds=int((~k[(k.partition == p) & (k.aggregator == a)].complete).sum())))
    for a, g in kc.groupby("aggregator"):
        A = g[g.partition == "iid"].set_index("seed").cost
        B = g[g.partition == "dir0.1"].set_index("seed").cost
        idx = A.index.intersection(B.index)
        if len(idx):
            dd = (A[idx] - B[idx]).to_numpy(float)
            kp.append(dict(aggregator=a, n=len(idx), mean_diff=round(dd.mean(), 2), dir_cheaper=int((dd > 0).sum()),
                           equal=int((dd == 0).sum()), dir_costlier=int((dd < 0).sum()),
                           p=sign_p(int((dd > 0).sum()), int((dd < 0).sum()))))
pd.DataFrame(kr).to_csv(f"{OUT}/k20.csv", index=False)
pd.DataFrame(kp).to_csv(f"{OUT}/k20_paired.csv", index=False)

for name in ["curves", "matched_quality", "matched_paired", "longer_paired", "k20", "k20_paired"]:
    d = pd.read_csv(f"{OUT}/{name}.csv") if os.path.getsize(f"{OUT}/{name}.csv") > 1 else pd.DataFrame()
    print(f"\n== {name} ({len(d)} rows)")
    if len(d):
        print(d.drop(columns=[c for c in d.columns if c in ("clean_f1_mean", "cost_median")]).to_string(index=False))
