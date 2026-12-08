"""Checks MPA-CPS modelling assumptions against a real production log.

Data: D. Levy, Production Analysis with Process Mining Technology, 4TU.ResearchData (2014),
doi:10.4121/uuid:68726926-5ac5-4fab-b873-ee76ea412399 (file Production_Data.csv).

Usage: python levy_analysis.py Production_Data.csv out_dir

What it measures
 1. Shift effect on processing time: log time per part, with a fixed effect for each
    activity-part pair, regressed on Afternoon and Night indicators (Morning = reference).
    95% intervals by cluster bootstrap over activity-part pairs.
 2. Weekly calendar and staffing: share of report starts per weekday and per shift.
 3. Variability: within-pair sd of log time per part (robust: MAD-based).
 4. Lag-1 correlation of consecutive reports on the same resource and part.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(src); d.columns = [c.strip().replace("  ", " ") for c in d.columns]
for c in ["Start Timestamp", "Complete Timestamp"]:
    d[c] = pd.to_datetime(d[c])
d["dur_min"] = (d["Complete Timestamp"] - d["Start Timestamp"]).dt.total_seconds() / 60
st = d["Start Timestamp"]
date_only = (st.dt.hour == 0) & (st.dt.minute == 0)   # start recorded as a date only
rng = np.random.default_rng(0)
res = {"rows": len(d), "period": [str(st.min().date()), str(d["Complete Timestamp"].max().date())],
       "cases": int(d["Case ID"].nunique()), "activities": int(d["Activity"].nunique()),
       "resources": int(d["Resource"].nunique()), "workers": int(d["Worker ID"].nunique()),
       "rows_with_date_only_start_excluded": int(date_only.sum())}

# production reports (type D) with a real start time and a completed quantity
p = d[(d["Report Type"] == "D") & ~date_only & (d["Qty Completed"] > 0)
      & (d["dur_min"] > 0) & (d["dur_min"] <= 12 * 60)].copy()
p["lu"] = np.log(p["dur_min"] / p["Qty Completed"])    # log minutes per part
p["grp"] = p["Activity"] + " | " + p["Part Desc."]
p = p[p.groupby("grp")["lu"].transform("size") >= 5].copy()
h = p["Start Timestamp"].dt.hour
p["shift"] = np.where((h >= 6) & (h < 14), "Morning", np.where((h >= 14) & (h < 22), "Afternoon", "Night"))
p["machine_op"] = p["Activity"].str.contains("Machine")
res["production_reports_used"] = len(p)
res["activity_part_pairs"] = int(p["grp"].nunique())


def shift_fe(q, B=2000):
    q = q.copy()
    q["y"] = q["lu"] - q.groupby("grp")["lu"].transform("mean")
    for s in ["Afternoon", "Night"]:
        q[s] = (q["shift"] == s).astype(float)
        q[s] = q[s] - q.groupby("grp")[s].transform("mean")
    X, y = q[["Afternoon", "Night"]].to_numpy(), q["y"].to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    groups = q["grp"].to_numpy(); ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    bs = np.array([np.linalg.lstsq(X[s], y[s], rcond=None)[0] for s in
                   (np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]) for _ in range(B))])
    outd = {}
    for k, s in enumerate(["Afternoon", "Night"]):
        lo, hi = np.percentile(bs[:, k], [2.5, 97.5])
        r = float(np.exp(b[k]))
        outd[s] = {"time_ratio_vs_morning": round(r, 3), "ci95": [round(float(np.exp(lo)), 3), round(float(np.exp(hi)), 3)],
                   "equivalent_f_s": round(2 - r, 3), "reports": int((q["shift"] == s).sum())}
    outd["Morning_reports"] = int((q["shift"] == "Morning").sum())
    return outd


res["shift_effect"] = {"all operations": shift_fe(p), "machine operations": shift_fe(p[p["machine_op"]])}

dd = d[~date_only]
res["weekday_share_of_starts"] = dd["Start Timestamp"].dt.day_name().value_counts(normalize=True).round(3).to_dict()
hh = dd["Start Timestamp"].dt.hour
res["shift_share_of_starts"] = {"Morning 06-14": round(float(((hh >= 6) & (hh < 14)).mean()), 3),
                                "Afternoon 14-22": round(float(((hh >= 14) & (hh < 22)).mean()), 3),
                                "Night 22-06": round(float(((hh >= 22) | (hh < 6)).mean()), 3)}

mad = p.groupby("grp")["lu"].apply(lambda s: 1.4826 * np.median(np.abs(s - s.median())))
res["within_pair_robust_sd_log_time"] = {"median": round(float(mad.median()), 3), "p25": round(float(mad.quantile(.25)), 3),
                                         "p75": round(float(mad.quantile(.75)), 3)}

q = p.sort_values("Start Timestamp").copy()
q["r"] = q["lu"] - q.groupby("grp")["lu"].transform("mean")
pairs = np.vstack([np.c_[v[:-1], v[1:]] for _, s in q.groupby(["Resource", "Part Desc."])
                   if len(v := s["r"].to_numpy()) >= 3])
r1 = float(np.corrcoef(pairs.T)[0, 1])
bs = [np.corrcoef(pairs[i].T)[0, 1] for i in rng.integers(0, len(pairs), (2000, len(pairs)))]
res["lag1_correlation"] = {"r": round(r1, 3), "ci95": [round(float(np.percentile(bs, 2.5)), 3),
                           round(float(np.percentile(bs, 97.5)), 3)], "pairs": int(len(pairs))}

(out / "levy_summary.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
