"""Compares MPA-CPS assumptions with the Future Factories (FF) analog dataset and tests
the reference detectors under the real non-attack disturbances observed in FF.

Data: R. Harik et al., Analog and Multi-modal Manufacturing Datasets Acquired on the
Future Factories Platform, arXiv:2401.15544 (2024), "Analog Dataset" folder.

Usage: python ff_analysis.py <FF Analog Dataset dir> <mpa-cps repo dir> <out dir>

Steps
 1. Cell cycles from Q_Cell_CycleCount; cycle time = time between counter changes.
 2. Stage time of robot r in a cycle = time during which any joint angle of r moves
    (|change| > 0.05 deg between samples; sample gaps clipped at 0.5 s).
    D1calR = D1-cal with a median baseline and a MAD-based threshold (robust to
    disturbances in the calibration day).
 3. Robust CV (IQR/1.349/median) of stage times in steady normal cycles, cross-stage
    correlation, lag-1 correlation between consecutive cycles.
 4. Non-attack slow cycles: excess over the median cycle time, rate per hour.
 5. Benign-disturbance test: MPA-CPS reference scenarios (sequential, seeds 1-3) with
    slow-cycle events added to normal production rows at the FF rate and with FF excess
    values; scored with D1 (fixed baseline) and D1-cal (calibrated on day 1).
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

ff, repo, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
res = {}

# 1. cycles
c = pd.read_csv(ff / "FFCell_CycleManagement.csv", low_memory=False)
c["_time"] = pd.to_datetime(c["_time"], format="ISO8601")
cc = c["Q_Cell_CycleCount"].to_numpy()
ch = np.flatnonzero(np.diff(cc) != 0) + 1
a_idx, b_idx = np.r_[0, ch], np.r_[ch, len(c) - 1]
t = c["_time"].to_numpy()
seg = pd.DataFrame({"start": t[a_idx], "end": t[b_idx]})
seg["dur"] = (seg["end"] - seg["start"]).dt.total_seconds()
desc = c["Description"].fillna("Normal").to_numpy()
seg["desc"] = [pd.Series(desc[a:b]).mode()[0] for a, b in zip(a_idx, b_idx)]
seg = seg.iloc[1:-1].reset_index(drop=True)   # drop partial first and last cycle

# 2. robot stage times
for r in ["R01", "R02", "R03", "R04"]:
    d = pd.read_csv(ff / f"{r}_Data.csv", low_memory=False, usecols=lambda k: k == "_time" or "JointAngle" in k)
    d["_time"] = pd.to_datetime(d["_time"], format="ISO8601")
    J = d.drop(columns="_time").to_numpy(float)
    dt = np.clip(d["_time"].diff().dt.total_seconds().fillna(0).to_numpy(), 0, 0.5)
    mv = np.r_[False, (np.abs(np.diff(J, axis=0)) > 0.05).any(axis=1)]
    tt = d["_time"].to_numpy()
    a = np.searchsorted(tt, seg["start"].to_numpy()); b = np.searchsorted(tt, seg["end"].to_numpy())
    seg[r] = [(dt[i:j] * mv[i:j]).sum() for i, j in zip(a, b)]
seg.to_csv(out / "ff_cycles.csv", index=False)

hours = seg["dur"].sum() / 3600
med = seg["dur"].median()
iqr_cv = lambda v: float((v.quantile(.75) - v.quantile(.25)) / 1.349 / v.median())
steady = seg[(seg["dur"] > med - 5) & (seg["dur"] < med + 5)]
res["cycles"] = {"count": len(seg), "hours": round(hours, 2), "median_cycle_s": round(med, 2),
                 "robust_cv_cycle_pct": round(100 * iqr_cv(seg["dur"]), 3),
                 "anomaly_labels": seg["desc"].value_counts().to_dict()}
k = steady[steady["desc"] == "Normal"]
res["stage_times_steady_normal_cycles"] = {
    r: {"median_s": round(float(k[r][k[r] > 5].median()), 2), "robust_cv_pct": round(100 * iqr_cv(k[r][k[r] > 5]), 2)}
    for r in ["R01", "R02", "R03", "R04"]}
res["stage_times_steady_normal_cycles"]["n_cycles"] = len(k)
C = steady[["R02", "R03", "R04"]].corr().to_numpy()
res["mean_cross_stage_correlation_R02_R04"] = round(float(C[np.triu_indices(3, 1)].mean()), 3)
lag = {}
contig = np.diff(steady.index.to_numpy()) == 1
for r in ["R02", "R03", "R04", "dur"]:
    x = steady[r].to_numpy()
    lag[r] = round(float(np.corrcoef(x[:-1][contig], x[1:][contig])[0, 1]), 3)
res["lag1_between_consecutive_cycles"] = lag | {"pairs": int(contig.sum())}

ex = (seg["dur"] - med).to_numpy()
bins = [(3, 10), (10, 60), (60, 600), (600, np.inf)]
res["slow_cycles_per_hour"] = {f"{lo}-{hi} s": round(float(((ex >= lo) & (ex < hi)).sum() / hours), 2) for lo, hi in bins}
# benign slow cycles: only cycles without a defect label, so that deliberately removed parts
# do not inflate the rate
unl = (seg["desc"] == "Normal").to_numpy()
hours_unl = seg.loc[unl, "dur"].sum() / 3600
benign = ex[unl & (ex >= 3) & (ex < 600)]
rate = len(benign) / hours_unl
res["slow_cycles_per_hour_unlabelled_only"] = round(rate, 2)
res["slow_cycles_per_hour_labelled_defect_cycles"] = round(float((~unl & (ex >= 3) & (ex < 600)).sum()
                                                                 / (seg.loc[~unl, "dur"].sum() / 3600)), 2)
res["benign_events_used"] = {"rate_per_hour": round(rate, 2), "excess_median_s": round(float(np.median(benign)), 1),
                             "excess_range_s": [round(float(benign.min()), 1), round(float(benign.max()), 1)]}

# 5. benign-disturbance test on MPA-CPS
sys.path.insert(0, str(repo / "scripts"))
import generate_v1_1 as G  # noqa: E402
THETA, K_CAL = 3.0, 4.0
NOM_SF = dict(G.SHIFT_FACTOR)
XC = [f"x_{s}" for s in G.STAGES]


def detect(df, calib):
    working = df["is_working"].astype(bool).to_numpy()
    x = df[XC].to_numpy()
    f = df["shift"].map(NOM_SF).to_numpy()
    md = (x - G.BASE[None, :] * (2 - f)[:, None]).mean(axis=1)
    d1 = (np.nan_to_num(md, nan=-np.inf) > THETA) & working
    sh = df["shift"].to_numpy(); base = np.zeros_like(x)
    for s_ in NOM_SF:
        base[sh == s_] = np.nanmean(x[calib & (sh == s_)], axis=0)
    mdc = (x - base).mean(axis=1)
    th = K_CAL * float(np.nanstd(mdc[calib]))
    d1c = (np.nan_to_num(mdc, nan=-np.inf) > th) & working
    # robust variant: median baseline and MAD-based threshold, same K
    base_r = np.zeros_like(x)
    for s_ in NOM_SF:
        base_r[sh == s_] = np.nanmedian(x[calib & (sh == s_)], axis=0)
    mdr = (x - base_r).mean(axis=1)
    v = mdr[calib]; v = v[~np.isnan(v)]
    th_r = K_CAL * 1.4826 * float(np.median(np.abs(v - np.median(v))))
    d1r = (np.nan_to_num(mdr, nan=-np.inf) > th_r) & working
    return d1, d1c, th, d1r, th_r


def scores(pred, gt, ddos, normal_prod, scope_extra, prod_hours, benign_mask, benign_events):
    sc = (ddos | ~gt) & scope_extra
    tp = int((pred & gt & sc).sum()); fp = int((pred & ~gt & sc).sum()); fn = int((~pred & gt & sc).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    m = np.concatenate([[0], (pred & normal_prod & scope_extra).astype(np.int8), [0]])
    hit = np.mean([pred[s:e].any() for s, e in benign_events]) if benign_events else np.nan
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "fa_episodes_per_h": int((np.diff(m) == 1).sum()) / prod_hours, "benign_events_alarmed": hit}


rows = []
for seed in [1, 2, 3]:
    cal = G.build_calendar()
    df, _ = G.generate(seed, "sequential", cal)
    calib = df["is_working"].astype(bool).to_numpy() & (df["timestamp"].to_numpy() < np.datetime64("2024-11-05T06:00:00"))
    for variant in ["published defaults", "with FF benign slow cycles"]:
        dfx = df.copy()
        events = []
        if variant != "published defaults":
            rng = np.random.default_rng(1000 + seed)
            at = dfx["attack_type"].astype(str).to_numpy()
            ok = dfx["is_working"].astype(bool).to_numpy() & (at == "Normal")
            n_ev = rng.poisson(rate * ok.sum() / 3600)
            cand = np.flatnonzero(ok)
            x = dfx[XC].to_numpy().copy()
            f = dfx["shift"].map(NOM_SF).to_numpy()
            for s0 in np.sort(rng.choice(cand, n_ev, replace=False)):
                j = int(rng.integers(6)); E = float(rng.choice(benign))
                L = int(round(G.BASE[j] * (2 - f[s0])))          # one cycle of the slowed stage
                e0 = min(s0 + L, len(dfx))
                seg_ok = ok[s0:e0]
                x[s0:e0, j][seg_ok] += E
                events.append((s0, e0))
            dfx[XC] = x
        gt = dfx["attack_flag"].astype(bool).to_numpy()
        ddos = (dfx["attack_type"].astype(str) == "DDoS_Delay").to_numpy()
        working = dfx["is_working"].astype(bool).to_numpy()
        normal_prod = ~gt & working
        d1, d1c, th, d1r, th_r = detect(dfx, calib)
        ph_all = working.sum() / 3600; ph_nc = (working & ~calib).sum() / 3600
        r1 = scores(d1, gt, ddos, normal_prod, np.ones_like(gt), ph_all, None, events)
        r2 = scores(d1c, gt, ddos, normal_prod, ~calib, ph_nc, None, events)
        r3 = scores(d1r, gt, ddos, normal_prod, ~calib, ph_nc, None, events)
        rows.append({"seed": seed, "variant": variant, "benign_events": len(events), "theta_cal": th, "theta_cal_robust": th_r}
                    | {f"D1_{k}": v for k, v in r1.items()} | {f"D1cal_{k}": v for k, v in r2.items()}
                    | {f"D1calR_{k}": v for k, v in r3.items()})
        print(rows[-1], flush=True)
bt = pd.DataFrame(rows); bt.to_csv(out / "ff_benign_test.csv", index=False)
summ = bt.groupby("variant").agg(["mean", "std"]).round(3)
summ.to_csv(out / "ff_benign_test_summary.csv")
res["benign_test_mean_over_seeds"] = {v: {c: round(float(g[c].mean()), 3) for c in g.columns if c not in ("seed", "variant")}
                                      for v, g in bt.groupby("variant")}
(out / "ff_summary.json").write_text(json.dumps(res, indent=2, default=str))
print(json.dumps(res, indent=2, default=str))
