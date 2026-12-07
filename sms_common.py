"""Part 1 of notebook 03 (reminder effect), saved as a module.

Notebooks 04 and 08 run `from sms_common import *` so they use exactly the same cohort, covariates,
cross-fitted propensity and outcome models, and AIPW scores as notebook 03. The code below is an
exact copy of notebook 03, sections 0-3; if you change one, change the other.
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
from config import OUT
SEED = 668
rng = np.random.default_rng(SEED)
CLIP = (0.02, 0.98)

df = pd.read_pickle(f"{OUT}/clean.pkl")

# ---------------- history known at BOOKING time (pre-treatment) ----------------
# A visit counts only if its appointment date is before this booking's scheduled date.
vis = (df.groupby(["PatientId", "appt_date"]).agg(n=("y", "size"), ns=("y", "sum")).reset_index()
         .sort_values(["PatientId", "appt_date"]))
vis["cum_n"] = vis.groupby("PatientId")["n"].cumsum()
vis["cum_ns"] = vis.groupby("PatientId")["ns"].cumsum()
q = df[["AppointmentID", "PatientId", "sched_date"]].copy()
q["key"] = q["sched_date"] - pd.Timedelta(days=1)          # strictly before the booking day
q = q.sort_values("key")
v = vis.rename(columns={"appt_date": "key"}).sort_values("key")
m = pd.merge_asof(q, v[["PatientId", "key", "cum_n", "cum_ns"]], on="key", by="PatientId",
                  direction="backward")
m["last_visit"] = pd.merge_asof(q, v[["PatientId", "key"]].assign(last=v["key"]), on="key",
                                by="PatientId", direction="backward")["last"].values
df = df.merge(m[["AppointmentID", "cum_n", "cum_ns", "last_visit"]], on="AppointmentID", how="left")
df["pre_visits"] = df["cum_n"].fillna(0)
df["pre_noshows"] = df["cum_ns"].fillna(0)
df["pre_any_noshow"] = (df["pre_noshows"] > 0).astype(int)
df["pre_days_since"] = (df["sched_date"] - df["last_visit"]).dt.days.fillna(-1)
df["book_day_index"] = (df["sched_date"] - pd.Timestamp("2016-04-29")).dt.days
df["neigh_code"] = df["Neighbourhood"].astype("category").cat.codes

# blackout days: appointment dates on which no 3+ day booking received an SMS
day_sms = df[df.lead >= 3].groupby("appt_date")["SMS"].mean()
BLACKOUT = day_sms[day_sms == 0].index
df["blackout"] = df["appt_date"].isin(BLACKOUT).astype(int)

COV = ["lead", "log_lead", "book_hour_sin", "book_hour_cos", "book_wday", "appt_wday", "mon_or_fri",
       "same_day_bookings", "Age", "male", "Scholarship", "Hypertension", "Diabetes", "Alcoholism",
       "Handicap", "neigh_code", "book_day_index", "pre_visits", "pre_noshows", "pre_any_noshow",
       "pre_days_since"]
HIST = ["pre_visits", "pre_noshows", "pre_any_noshow", "pre_days_since"]

# Main cohort: 3+ day bookings on days the SMS system was working. On the 7 blackout days nobody
# could receive an SMS, so those days break overlap; they are analysed separately (natural experiment).
c_full = df[df.lead >= 3].reset_index(drop=True)
c = c_full[c_full.blackout == 0].reset_index(drop=True)
T = c["SMS"].values
Y = c["y"].values
G = c["PatientId"].values
folds = list(GroupKFold(n_splits=5).split(c, groups=G))


def lgbm():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                              verbose=-1, force_row_wise=True, deterministic=True)


def crossfit(X, T, Y):
    """Out-of-fold propensity e(x) and outcome models mu0(x), mu1(x)."""
    e = np.zeros(len(T)); mu0 = np.zeros(len(T)); mu1 = np.zeros(len(T))
    for fi, oi in folds:
        e[oi] = lgbm().fit(X[fi], T[fi]).predict_proba(X[oi])[:, 1]
        for t, store in ((0, mu0), (1, mu1)):
            idx = fi[T[fi] == t]
            store[oi] = lgbm().fit(X[idx], Y[idx]).predict_proba(X[oi])[:, 1]
    return e, mu0, mu1


def aipw_scores(T, Y, e, mu0, mu1, clip=CLIP):
    e = np.clip(e, *clip)
    return (mu1 - mu0 + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e),
            mu1 + T * (Y - mu1) / e, mu0 + (1 - T) * (Y - mu0) / (1 - e))


def cluster_ci(phi, groups):
    """Mean of influence scores with a patient-clustered standard error."""
    est = phi.mean()
    s = pd.Series(phi - est).groupby(groups).sum().values
    se = np.sqrt((s ** 2).sum()) / len(phi)
    return est, est - 1.96 * se, est + 1.96 * se, se


def evalue(rr):
    rr = 1 / rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))


def pp(t):
    return tuple(round(100 * x, 2) for x in t[:3])


X = c[COV].values
e, mu0, mu1 = crossfit(X, T, Y)
tau_i, y1_i, y0_i = aipw_scores(T, Y, e, mu0, mu1)

res = {"cohort_n": int(len(c)), "treated_share": float(T.mean()), "noshow_rate": float(Y.mean()),
       "blackout_days": [d.strftime("%Y-%m-%d") for d in BLACKOUT]}
