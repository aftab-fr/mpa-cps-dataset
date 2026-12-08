"""Usage: python scripts/sensitivity_analysis.py <repo_dir> <out_dir> [all|baseline|seeds|noise|phi|ddos|spoof|load|mismatch]

One-at-a-time sensitivity and uncertainty analysis for the MPA-CPS v1.1 generator.

Runs the published generator in memory with changed parameters and scores the
published reference detectors (same rules as technical_validation.py).
Detector residuals always use the NOMINAL shift baseline, so a parameter change
in the generator that the detector does not know about acts as model mismatch.
"""
from __future__ import annotations
import sys, json, time, importlib, copy
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "scripts"))
import generate_v1_1 as G  # noqa: E402

NOM_BASE = G.BASE.copy()
NOM_SF = dict(G.SHIFT_FACTOR)
DEFAULTS = dict(NOISE_SD=G.NOISE_SD, NOISE_PHI=G.NOISE_PHI, DDOS_MAG=G.DDOS_MAG,
                SPOOF_MAG=G.SPOOF_MAG, FREEZE_MAG=G.FREEZE_MAG, MAINT_OFFSET=G.MAINT_OFFSET,
                SHIFT_FACTOR=dict(G.SHIFT_FACTOR), SHIFT_LOAD=dict(G.SHIFT_LOAD), BASE=G.BASE.copy())
THETA, FLAT = 3.0, 60
K_CAL = 4.0  # threshold = 4 x sd of the mean residual on the calibration day
XCOLS = [f"x_{s}" for s in G.STAGES]
DED = {1: "R3_Welder", 2: "R4_AssemblyBot", 3: "R5_TestStation", 4: "R6_PaintBooth"}


def set_params(**kw):
    p = copy.deepcopy(DEFAULTS); p.update(kw)
    G.NOISE_SD, G.NOISE_PHI = p["NOISE_SD"], p["NOISE_PHI"]
    G.DDOS_MAG, G.SPOOF_MAG, G.FREEZE_MAG = p["DDOS_MAG"], p["SPOOF_MAG"], p["FREEZE_MAG"]
    G.MAINT_OFFSET = p["MAINT_OFFSET"]
    G.SHIFT_FACTOR.clear(); G.SHIFT_FACTOR.update(p["SHIFT_FACTOR"])
    G.SHIFT_LOAD.clear(); G.SHIFT_LOAD.update(p["SHIFT_LOAD"])
    G.BASE = np.asarray(p["BASE"], dtype=float)


def score(df, ev_rows):
    working = df["is_working"].astype(bool).to_numpy()
    state = df["calendar_state"].to_numpy()
    f = df["shift"].map(NOM_SF).to_numpy()
    x = df[XCOLS].to_numpy()
    md = (x - NOM_BASE[None, :] * (2 - f)[:, None]).mean(axis=1)  # nominal baseline
    d1_noc = np.nan_to_num(md, nan=-np.inf) > THETA
    d1 = d1_noc & working
    flat = np.zeros(len(df), dtype=bool)
    for c in XCOLS:
        roll = df[c].rolling(FLAT, min_periods=FLAT)
        flat |= np.nan_to_num((roll.max() - roll.min()).to_numpy(), nan=1.0) == 0.0
    d3 = flat & working
    at = df["attack_type"].astype(str).to_numpy()
    gt = at != "Normal"
    eid = df["event_id"].fillna("").astype(str).to_numpy()
    normal_prod = ~gt & working
    ddos_scope = (at == "DDoS_Delay") | ~gt

    def pr(pred, sc):
        tp = int((pred & gt & sc).sum()); fp = int((pred & ~gt & sc).sum()); fn = int((~pred & gt & sc).sum())
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    # D1-cal: baseline per stage and shift and threshold k*sd, both estimated on the attack-free
    # calibration day (first production day), so the detector does not need the nominal model
    ts = df["timestamp"].to_numpy()
    calib = working & (ts < np.datetime64("2024-11-05T06:00:00"))
    sh = df["shift"].to_numpy()
    base_cal = np.zeros_like(x)
    for s_ in ["Morning", "Afternoon", "Night"]:
        m_ = sh == s_
        base_cal[m_] = np.nanmean(x[calib & m_], axis=0)
    md_cal = (x - base_cal).mean(axis=1)
    sd_cal = float(np.nanstd(md_cal[calib]))
    theta_cal = K_CAL * sd_cal
    d1c = (np.nan_to_num(md_cal, nan=-np.inf) > theta_cal) & working
    pc, rc, f1c = pr(d1c, ddos_scope & ~calib)
    mc = np.concatenate([[0], (d1c & normal_prod & ~calib).astype(np.int8), [0]])
    fac = int((np.diff(mc) == 1).sum()) / ((working & ~calib).sum() / 3600)
    p, r, f1 = pr(d1, ddos_scope)
    pn, _, _ = pr(d1_noc, ddos_scope)
    m = np.concatenate([[0], (d1 & normal_prod).astype(np.int8), [0]])
    fa_ep = int((np.diff(m) == 1).sum())
    out = {"D1_ddos_precision": p, "D1_ddos_recall": r, "D1_ddos_f1": f1, "D1noC_ddos_precision": pn,
           "D1_fa_episodes_per_h": fa_ep / (working.sum() / 3600),
           "D1noC_maint_alarm_share": float(d1_noc[state == "Maintenance"].mean()),
           "D1cal_ddos_precision": pc, "D1cal_ddos_recall": rc, "D1cal_ddos_f1": f1c,
           "D1cal_fa_episodes_per_h": fac, "D1cal_theta": theta_cal}
    det = {"DDoS_Delay": [0, 0], "freeze": [0, 0], "replay": [0, 0], "Ransomware_Freeze": [0, 0]}
    ratios = []
    for e in ev_rows:
        idx = np.flatnonzero(eid == e["event_id"])
        if e["attack_type"] == "DDoS_Delay":
            k, hit = "DDoS_Delay", d1[idx].any()
        elif e["attack_type"] == "Sensor_Spoofing":
            k, hit = e["mode"], d3[idx].any()
            j = G.STAGES.index(e["target_stages"])
            if j in DED:
                r_ = f"occ_{DED[j]}"
                ref = normal_prod & (df["shift"].to_numpy() == e["shift_at_start"])
                ratios.append(df[r_].to_numpy()[idx].mean() / df[r_].to_numpy()[ref].mean())
        else:
            k, hit = "Ransomware_Freeze", np.isnan(x[idx]).any(axis=1).any()
        det[k][0] += int(hit); det[k][1] += 1
    for k, (h, n) in det.items():
        out[f"events_{k}"] = f"{h}/{n}"; out[f"hits_{k}"] = h; out[f"n_{k}"] = n
    out["spoof_occ_ratio_mean"] = float(np.mean(ratios)) if ratios else np.nan
    out["spoof_occ_ratio_n"] = len(ratios)
    out["normal_mean_resid_sd"] = float(np.nanstd(md[normal_prod]))
    out["normal_mean_resid_mean"] = float(np.nanmean(md[normal_prod]))
    return out


def run(group, label, seeds, topology="sequential", **kw):
    rows = []
    for s in seeds:
        set_params(**kw)
        cal = G.build_calendar()
        t0 = time.time()
        df, ev = G.generate(s, topology, cal)
        res = score(df, ev)
        rows.append({"group": group, "setting": label, "seed": s, "topology": topology,
                     "secs": round(time.time() - t0, 1)} | res)
        print(group, label, s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()
                                 if k.startswith(("D1_ddos_p", "D1_ddos_r", "events", "D1_fa", "spoof_occ_ratio_mean"))},
              flush=True)
    return rows


if __name__ == "__main__":
    which = sys.argv[3] if len(sys.argv) > 3 else "all"
    S3 = [1, 2, 3]
    plan = []
    if which in ("baseline", "all"):
        plan.append(("baseline", "default", S3, {}))
    if which in ("seeds", "all"):
        plan.append(("seeds", "default, seeds 1-20", list(range(1, 21)), {}))
    if which in ("noise", "all"):
        for sd in [1.0, 3.0, 4.0, 6.0, 8.0]:
            plan.append(("noise_sd", f"{sd:g}", S3, {"NOISE_SD": sd}))
    if which in ("phi", "all"):
        for ph in [0.0, 0.3, 0.9]:
            plan.append(("noise_phi", f"{ph:g}", S3, {"NOISE_PHI": ph}))
    if which in ("ddos", "all"):
        for lo, hi in [(1, 3), (2, 5), (10, 20)]:
            plan.append(("ddos_mag", f"{lo}-{hi}", S3, {"DDOS_MAG": (float(lo), float(hi))}))
    if which in ("spoof", "all"):
        for lo, hi in [(1, 3), (2, 4), (8, 16)]:
            plan.append(("spoof_mag", f"{lo}-{hi}", S3, {"SPOOF_MAG": (float(lo), float(hi))}))
    if which in ("load", "all"):
        for lab, ld in [("0.60/0.55/0.45", (0.60, 0.55, 0.45)), ("0.90/0.85/0.75", (0.90, 0.85, 0.75))]:
            plan.append(("shift_load", lab, S3, {"SHIFT_LOAD": dict(zip(NOM_SF, ld))}))
    if which in ("mismatch", "all"):
        # generator uses other shift factors; detector keeps nominal 1.0/0.9/0.8
        for lab, sf in [("true 1.0/0.92/0.84", (1.0, 0.92, 0.84)), ("true 1.0/0.88/0.76", (1.0, 0.88, 0.76)),
                        ("true 1.0/0.85/0.70", (1.0, 0.85, 0.70))]:
            plan.append(("shift_factor_mismatch", lab, S3, {"SHIFT_FACTOR": dict(zip(NOM_SF, sf))}))
        # generator base durations off by a fixed relative bias the detector does not know
        for b in [0.01, 0.02, 0.03, 0.05]:
            plan.append(("base_duration_bias", f"+{int(b*100)}%", S3, {"BASE": NOM_BASE * (1 + b)}))
        rng = np.random.default_rng(123)
        pert = rng.uniform(-0.05, 0.05, 6)
        plan.append(("base_duration_bias", "random +/-5% per stage", S3, {"BASE": NOM_BASE * (1 + pert)}))
    rows = []
    for g, lab, seeds, kw in plan:
        rows += run(g, lab, seeds, **kw)
        pd.DataFrame(rows).to_csv(OUT / f"sens_{which}.csv", index=False)
    print("DONE")
