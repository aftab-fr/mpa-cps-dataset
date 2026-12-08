"""Scores the reference detectors on scenarios generated with and without --benign-rate.

Usage: python scripts/benign_check.py <dir without benign> <dir with benign> <out.csv>

Checks that the attack labels and events are identical in both runs, that slow cycles
touch only normal production rows, then scores D1 (fixed baseline, theta = 3 s),
D1-cal (mean baseline and 4 sd on the attack-free first day) and D1-cal-R (median
baseline and 4 x 1.4826 x MAD on that day) for DDoS detection.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_v1_1 as G  # noqa: E402

a_dir, b_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
XC = [f"x_{s}" for s in G.STAGES]
NOM = dict(G.SHIFT_FACTOR)
THETA, K = 3.0, 4.0
CAL_END = np.datetime64("2024-11-05T06:00:00")


def score(df):
    working = df["is_working"].astype(bool).to_numpy()
    ts = pd.to_datetime(df["timestamp"]).to_numpy()
    calib = working & (ts < CAL_END)
    sh = df["shift"].to_numpy()
    x = df[XC].to_numpy(float)
    gt = df["attack_flag"].astype(bool).to_numpy()
    ddos = (df["attack_type"] == "DDoS_Delay").to_numpy()
    normal = ~gt & working
    f = df["shift"].map(NOM).to_numpy()
    md = (x - G.BASE[None, :] * (2 - f)[:, None]).mean(axis=1)
    preds = {"D1": (np.nan_to_num(md, nan=-np.inf) > THETA) & working}
    for name, centre, spread in [("D1-cal", np.nanmean, lambda v: np.std(v)),
                                 ("D1-cal-R", np.nanmedian, lambda v: 1.4826 * np.median(np.abs(v - np.median(v))))]:
        base = np.zeros_like(x)
        for s_ in NOM:
            base[sh == s_] = centre(x[calib & (sh == s_)], axis=0)
        m = (x - base).mean(axis=1)
        v = m[calib]; v = v[~np.isnan(v)]
        th = K * float(spread(v))
        preds[name] = (np.nan_to_num(m, nan=-np.inf) > th) & working
        preds[name + "_theta"] = th
    res = {}
    benign = df["benign_disturbance"].astype(bool).to_numpy() if "benign_disturbance" in df else np.zeros(len(df), bool)
    for name in ["D1", "D1-cal", "D1-cal-R"]:
        p = preds[name]
        scope = (ddos | ~gt) & (np.ones_like(gt) if name == "D1" else ~calib)
        tp = int((p & gt & scope).sum()); fp = int((p & ~gt & scope).sum()); fn = int((~p & gt & scope).sum())
        P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
        mm = np.concatenate([[0], (p & normal & scope).astype(np.int8), [0]])
        hours = (working & scope).sum() / 3600
        # share of slow-cycle events that raise at least one alarm
        b = np.concatenate([[0], benign.astype(np.int8), [0]]); st = np.flatnonzero(np.diff(b) == 1); en = np.flatnonzero(np.diff(b) == -1)
        hit = float(np.mean([p[s:e].any() for s, e in zip(st, en)])) if len(st) else np.nan
        res |= {f"{name}_P": P, f"{name}_R": R, f"{name}_F1": 2 * P * R / (P + R) if P + R else 0.0,
                f"{name}_FA_per_h": int((np.diff(mm) == 1).sum()) / hours, f"{name}_slow_cycles_alarmed": hit}
    res["theta_cal"] = preds["D1-cal_theta"]; res["theta_cal_R"] = preds["D1-cal-R_theta"]
    res["slow_cycle_episodes"] = int((np.diff(np.concatenate([[0], benign.astype(np.int8)])) == 1).sum())
    return res


rows = []
lab = ["attack_flag", "attack_type", "event_id", "attack_phase", "injected_delay_s", "true_x_spoofed"]
for fa in sorted((a_dir / "data").glob("*.csv.gz")):
    fb = b_dir / "data" / fa.name
    A = pd.read_csv(fa, low_memory=False); B = pd.read_csv(fb, low_memory=False)
    assert A[lab].equals(B[lab]), f"attack labels differ in {fa.name}"
    bd = B["benign_disturbance"].astype(bool)
    assert not (bd & (B["attack_flag"] == 1)).any() and (B.loc[bd, "calendar_state"] == "Production").all()
    for variant, df in [("published defaults", A), ("with --benign-rate", B)]:
        rows.append({"scenario": fa.name.split("v1.1_")[1].split(".csv")[0], "variant": variant} | score(df))
        print(rows[-1]["scenario"], variant, {k: round(v, 3) for k, v in rows[-1].items() if k.endswith(("_P", "_R", "FA_per_h"))}, flush=True)
r = pd.DataFrame(rows); r.to_csv(out, index=False)
print(r.drop(columns="scenario").groupby("variant").agg(["mean", "std"]).round(3).T.to_string())
