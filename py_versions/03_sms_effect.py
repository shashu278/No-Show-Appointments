# Lets this file find config.py, simcore.py and sms_common.py in the project folder,
# whether it runs as a script or cell by cell in the VS Code Interactive Window.
import sys, pathlib
try:
    _here = pathlib.Path(__file__).resolve().parent
except NameError:  # Interactive Window: no __file__, working folder is this file's folder
    _here = pathlib.Path.cwd()
sys.path.insert(0, str(_here if (_here / "config.py").exists() else _here.parent))

# %% [markdown]
# # 03 · Effect of SMS reminders
#
# Estimates how much an SMS reminder lowers the chance of a no-show. Reminders were not random: only bookings made 3+ days ahead could receive one. Two approaches are used:
# - **Design A:** compare reminded and unreminded bookings after adjusting for 21 measured covariates (AIPW, IPTW, X-learner, lead-day stratification).
# - **Design B:** a natural experiment using seven days on which no reminders were sent to anyone.
#
# Sections 0–3 are also saved as `sms_common.py`, which notebooks 04 and 08 import.
#
# **Input:** `out/clean.pkl`  
# **Output:** `out/sms_results.json`

# %% [markdown]
# ## Imports and settings
# Propensity scores are clipped to [0.02, 0.98].

# %%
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

# %% [markdown]
# ## History known at booking time
# For a causal analysis, covariates must be fixed before the reminder could matter, so history here counts only visits before the booking was made.

# %%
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

# %% [markdown]
# ## Outage days and the analysis cohort
# On seven appointment days none of the 3+-day bookings received an SMS, while about 82% did on other days. Those days are left out of Design A and used in Design B. The cohort is 3+-day bookings on the remaining days, and `COV` lists the 21 covariates.

# %%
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


# %% [markdown]
# ## Cross-fitting and the AIPW estimator
# - `crossfit` trains, in five patient-grouped folds, a propensity model (probability of receiving an SMS) and two outcome models (no-show probability without and with an SMS). Each booking is predicted by models that never saw it.
# - `aipw_scores` gives each booking a doubly robust score, and their mean is the effect. The estimate stays consistent if either the propensity model or the outcome models are correct.
# - `cluster_ci` computes standard errors clustered by patient, and `evalue` computes the E-value.

# %%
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

# %% [markdown]
# ## Estimating the effect several ways
# Raw comparisons first, then stratification by lead-time day, stabilised IPTW, AIPW and the X-learner. Stratified and IPTW intervals come from a patient-level bootstrap.

# %%
# ---------------- 1. five ways to estimate the same effect ----------------
all_df = df.copy()
res["raw_all_visits"] = float(all_df.loc[all_df.SMS == 1, "y"].mean() - all_df.loc[all_df.SMS == 0, "y"].mean())
res["raw_all_visits_rates"] = [float(all_df.loc[all_df.SMS == 0, "y"].mean()),
                               float(all_df.loc[all_df.SMS == 1, "y"].mean())]
res["raw_full_3plus"] = float(c_full.loc[c_full.SMS == 1, "y"].mean() - c_full.loc[c_full.SMS == 0, "y"].mean())
res["raw_full_3plus_rates"] = [float(c_full.loc[c_full.SMS == 0, "y"].mean()), float(c_full.loc[c_full.SMS == 1, "y"].mean())]
res["full_3plus_n"] = int(len(c_full))
res["raw_cohort"] = float(Y[T == 1].mean() - Y[T == 0].mean())
res["raw_cohort_rates"] = [float(Y[T == 0].mean()), float(Y[T == 1].mean())]


def stratified(frame):
    """Exact standardisation over lead-time days (lead capped at 60), weights = cohort share."""
    f = frame.assign(L=frame["lead"].clip(upper=60))
    g = f.groupby(["L", "SMS"])["y"].mean().unstack()
    w = f.groupby("L").size()
    ok = g.dropna().index
    return float(((g.loc[ok, 1] - g.loc[ok, 0]) * w[ok]).sum() / w[ok].sum())


def iptw(T, Y, e):
    e = np.clip(e, *CLIP)
    w1, w0 = T / e, (1 - T) / (1 - e)
    return (w1 * Y).sum() / w1.sum() - (w0 * Y).sum() / w0.sum()


# X-learner (Kunzel et al. 2019)
def xlearner(X, T, Y, e):
    tau = np.zeros(len(T))
    for fi, oi in folds:
        f0, f1 = fi[T[fi] == 0], fi[T[fi] == 1]
        m0 = lgbm().fit(X[f0], Y[f0]); m1 = lgbm().fit(X[f1], Y[f1])
        d1 = Y[f1] - m0.predict_proba(X[f1])[:, 1]        # imputed effect for treated
        d0 = m1.predict_proba(X[f0])[:, 1] - Y[f0]        # imputed effect for controls
        reg = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                   random_state=SEED, verbose=-1, force_row_wise=True, deterministic=True)
        t1 = lgb.LGBMRegressor(**reg).fit(X[f1], d1).predict(X[oi])
        t0 = lgb.LGBMRegressor(**reg).fit(X[f0], d0).predict(X[oi])
        ee = np.clip(e[oi], *CLIP)
        tau[oi] = ee * t0 + (1 - ee) * t1
    return tau


tau_x = xlearner(X, T, Y, e)


# patient bootstrap for stratified, IPTW (propensity held fixed) and X-learner average
def boot_ci(fn, B=300):
    uniq = np.unique(G)
    pos = pd.Series(np.arange(len(G))).groupby(G).apply(np.array).to_dict()
    vals = []
    for _ in range(B):
        idx = np.concatenate([pos[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        vals.append(fn(idx))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


est = {
    "Stratified by lead-time day": (stratified(c), *boot_ci(lambda i: stratified(c.iloc[i]))),
    "IPTW (stabilised)": (iptw(T, Y, e), *boot_ci(lambda i: iptw(T[i], Y[i], e[i]))),
    "AIPW (doubly robust)": cluster_ci(tau_i, G)[:3],
    "X-learner (average)": (float(tau_x.mean()), np.nan, np.nan),
}
res["estimates"] = {k: pp(v) for k, v in est.items()}
mu0_hat, mu1_hat = y0_i.mean(), y1_i.mean()
res["potential_outcomes"] = {"no_sms": round(100 * mu0_hat, 2), "sms": round(100 * mu1_hat, 2)}
rr = mu1_hat / mu0_hat
a_est, a_lo, a_hi, a_se = cluster_ci(tau_i, G)
rr_ci_close = (mu1_hat - (a_est - a_hi)) / mu0_hat        # CI bound closest to the null, on RR scale
res["risk_ratio"] = round(rr, 3)
res["relative_reduction_pct"] = round(100 * (1 - rr), 1)
res["e_value"] = round(evalue(rr), 2)
res["e_value_ci"] = round(evalue(min(rr_ci_close, 0.9999)), 2)
res["nnt"] = round(1 / abs(a_est), 1)
print("Estimates:", res["estimates"], "RR", res["risk_ratio"], "E", res["e_value"], res["e_value_ci"])

# %% [markdown]
# ## Effect by lead-time band

# %%
# ---------------- 2. effect by lead-time band ----------------
bands = [(3, 6, "3-6 days"), (7, 21, "7-21 days"), (22, 30, "22-30 days"), (31, 999, "31+ days")]
by_band = []
for lo, hi, name in bands:
    msk = (c["lead"] >= lo) & (c["lead"] <= hi)
    est_b = cluster_ci(tau_i[msk.values], G[msk.values])
    by_band.append({"band": name, "n": int(msk.sum()), "sms_share": round(float(T[msk].mean()), 3),
                    "noshow_no_sms": round(100 * float(Y[msk & (T == 0)].mean()), 1),
                    "noshow_sms": round(100 * float(Y[msk & (T == 1)].mean()), 1),
                    "aipw_pp": pp(est_b), "x_learner_pp": round(100 * float(tau_x[msk].mean()), 2)})
res["by_band"] = by_band
print(pd.DataFrame(by_band).to_string())

# %% [markdown]
# ## Effect by baseline risk
# Bookings are split into thirds by their predicted no-show rate without an SMS.

# %%
# ---------------- 3. who it helps: doubly robust group effects ----------------
c["age_grp"] = pd.cut(c["Age"], [-1, 12, 17, 34, 59, 200], labels=["0-12", "13-17", "18-34", "35-59", "60+"])
c["risk_tercile"] = pd.qcut(mu0, 3, labels=["Low", "Medium", "High"])   # predicted no-show risk WITHOUT SMS
c["hist"] = np.select([c.pre_visits == 0, c.pre_any_noshow == 1], ["No earlier visit", "Missed before"],
                      "Attended before")
groups = {"Age group": "age_grp", "Baseline risk (no-SMS prediction)": "risk_tercile",
          "Bolsa Familia": "Scholarship", "Past attendance": "hist", "Gender (1 = male)": "male"}
gate = []
for label, col in groups.items():
    for lvl, idx in c.groupby(col, observed=True).groups.items():
        ii = np.asarray(idx)
        g_est = cluster_ci(tau_i[ii], G[ii])
        gate.append({"dimension": label, "group": str(lvl), "n": int(len(ii)),
                     "baseline_noshow_pct": round(100 * float(y0_i[ii].mean()), 1),
                     "aipw_pp": pp(g_est), "x_learner_pp": round(100 * float(tau_x[ii].mean()), 2)})
res["gate"] = gate
print(pd.DataFrame(gate).to_string())
res["x_learner_spread"] = {k: round(100 * float(np.percentile(tau_x, p)), 2)
                           for k, p in (("p10", 10), ("p50", 50), ("p90", 90))}
res["x_learner_share_negative"] = round(float((tau_x < 0).mean()), 3)


# %% [markdown]
# ## Checks: balance, overlap, trimming and a negative control
# - Covariate balance before and after weighting (standardised mean differences).
# - Range of the propensity scores.
# - AIPW restricted to propensities between 0.05 and 0.95.
# - A negative-control outcome the SMS cannot cause (a no-show before the booking was made), which should show no effect.

# %%
# ---------------- 4. robustness ----------------
def smd(x, t, w=None):
    w = np.ones(len(x)) if w is None else w
    m1 = np.average(x[t == 1], weights=w[t == 1]); m0 = np.average(x[t == 0], weights=w[t == 0])
    v1 = np.average((x[t == 1] - m1) ** 2, weights=w[t == 1]); v0 = np.average((x[t == 0] - m0) ** 2, weights=w[t == 0])
    return (m1 - m0) / np.sqrt((x[t == 1].var() + x[t == 0].var()) / 2) if (v1 + v0) > 0 else 0.0


ec = np.clip(e, *CLIP)
pT = T.mean()
w_st = np.where(T == 1, pT / ec, (1 - pT) / (1 - ec))
bal = [{"covariate": k, "smd_before": round(float(smd(c[k].values.astype(float), T)), 3),
        "smd_after": round(float(smd(c[k].values.astype(float), T, w_st)), 3)} for k in COV]
bal = sorted(bal, key=lambda r: -abs(r["smd_before"]))
res["balance"] = bal
res["max_smd_before"] = max(abs(b["smd_before"]) for b in bal)
res["max_smd_after"] = max(abs(b["smd_after"]) for b in bal)

res["propensity"] = {"min": round(float(e.min()), 3), "p1": round(float(np.percentile(e, 1)), 3),
                     "p50": round(float(np.median(e)), 3), "p99": round(float(np.percentile(e, 99)), 3),
                     "max": round(float(e.max()), 3), "share_clipped": round(float(((e < CLIP[0]) | (e > CLIP[1])).mean()), 4),
                     "max_weight": round(float(w_st.max()), 1)}
keep = (e >= 0.05) & (e <= 0.95)
res["trimmed_0.05_0.95"] = {"n": int(keep.sum()), "aipw_pp": pp(cluster_ci(tau_i[keep], G[keep]))}

# negative control outcome: SMS for THIS booking cannot change no-shows that happened before it was made
Xn = c[[k for k in COV if k not in HIST]].values
Yn = c["pre_any_noshow"].values
en, m0n, m1n = crossfit(Xn, T, Yn)
nco = cluster_ci(aipw_scores(T, Yn, en, m0n, m1n)[0], G)
res["negative_control_pp"] = pp(nco)
res["negative_control_raw_pp"] = round(100 * float(Yn[T == 1].mean() - Yn[T == 0].mean()), 2)

# %% [markdown]
# ## Design B: natural experiment
# Compares no-show rates on outage days and normal days within the same lead-time day. Same-day and 1–2-day bookings, which never receive reminders, act as a placebo. Dividing by the share of bookings normally reminded gives the effect per SMS sent. The last block reruns AIPW on all 3+-day bookings including outage days, for comparison.

# %%
# ---------------- 5. natural experiment: the 7 days with no SMS at all ----------------
df["grp"] = np.select([df.lead == 0, df.lead <= 2], ["Same day", "1-2 days ahead"], "3+ days ahead")
ne = (df.groupby(["grp", "blackout"]).agg(n=("y", "size"), noshow=("y", "mean"), sms=("SMS", "mean"))
        .reset_index())
res["natural_experiment_table"] = ne.round(4).to_dict("records")

# DiD with lead-time-day adjustment: within each lead day, compare blackout vs active days.
def did(frame):
    f = frame.assign(L=frame["lead"].clip(upper=60))
    g = f.groupby(["L", "blackout"])["y"].mean().unstack().dropna()
    w = f.groupby("L").size()[g.index]
    return g, w


def itt_3plus(frame):
    g, w = did(frame[frame.lead >= 3])
    return float(((g[0] - g[1]) * w).sum() / w.sum())   # active minus blackout (negative = SMS days lower)


def placebo_02(frame):
    g, w = did(frame[frame.lead <= 2])
    return float(((g[0] - g[1]) * w).sum() / w.sum())


uptake = float(df.loc[(df.lead >= 3) & (df.blackout == 0), "SMS"].mean())
Gd = df["PatientId"].values
uniq = np.unique(Gd)
pos = pd.Series(np.arange(len(Gd))).groupby(Gd).apply(np.array).to_dict()
bi, bp = [], []
for _ in range(300):
    idx = np.concatenate([pos[u] for u in rng.choice(uniq, len(uniq), replace=True)])
    s = df.iloc[idx]
    bi.append(itt_3plus(s)); bp.append(placebo_02(s))
itt = itt_3plus(df); plc = placebo_02(df)
res["natural_experiment"] = {
    "uptake_active_days": round(uptake, 4),
    "itt_pp": [round(100 * itt, 2), round(100 * np.percentile(bi, 2.5), 2), round(100 * np.percentile(bi, 97.5), 2)],
    "placebo_0_2_days_pp": [round(100 * plc, 2), round(100 * np.percentile(bp, 2.5), 2), round(100 * np.percentile(bp, 97.5), 2)],
    "did_pp": round(100 * (itt - plc), 2),
    "wald_per_sms_pp": [round(100 * itt / uptake, 2), round(100 * np.percentile(bi, 2.5) / uptake, 2),
                        round(100 * np.percentile(bi, 97.5) / uptake, 2)],
}
# Sensitivity: all 3+ day bookings, including the outage days
Xa, Ta, Ya, Ga = c_full[COV].values, c_full["SMS"].values, c_full["y"].values, c_full["PatientId"].values
fa = list(GroupKFold(5).split(Xa, groups=Ga))
ea = np.zeros(len(Ta)); m0a = np.zeros(len(Ta)); m1a = np.zeros(len(Ta))
for fi, oi in fa:
    ea[oi] = lgbm().fit(Xa[fi], Ta[fi]).predict_proba(Xa[oi])[:, 1]
    for t, store in ((0, m0a), (1, m1a)):
        ii = fi[Ta[fi] == t]
        store[oi] = lgbm().fit(Xa[ii], Ya[ii]).predict_proba(Xa[oi])[:, 1]
res["aipw_full_cohort_pp"] = pp(cluster_ci(aipw_scores(Ta, Ya, ea, m0a, m1a)[0], Ga))
eca = np.clip(ea, *CLIP); pa = Ta.mean(); wa = np.where(Ta == 1, pa / eca, (1 - pa) / (1 - eca))
res["full_cohort_max_smd_after"] = round(max(abs(float(smd(c_full[k].values.astype(float), Ta, wa))) for k in COV), 3)
res["full_cohort_worst_covariate"] = max(COV, key=lambda k: abs(float(smd(c_full[k].values.astype(float), Ta, wa))))
print(json.dumps({k: res[k] for k in ["natural_experiment", "aipw_full_cohort_pp", "full_cohort_max_smd_after", "negative_control_pp",
                                      "trimmed_0.05_0.95", "max_smd_before", "max_smd_after", "propensity",
                                      "e_value", "e_value_ci", "risk_ratio", "nnt", "potential_outcomes",
                                      "x_learner_spread", "x_learner_share_negative"]}, indent=1))

# reminder share and no-show by lead day (for the chart)
lead_tab = (df.assign(L=df["lead"].clip(upper=30)).groupby("L")
              .agg(n=("y", "size"), sms_share=("SMS", "mean"), noshow=("y", "mean")).reset_index())
res["lead_table"] = lead_tab.round(4).to_dict("records")
json.dump(res, open(f"{OUT}/sms_results.json", "w"), indent=1, default=float)
print(pd.DataFrame(bal).head(8).to_string())

# %% [markdown]
# ## Results
# Share of bookings reminded and the no-show rate by lead time, then every estimate with its 95% interval.

# %%
import matplotlib.pyplot as plt
from config import FIG

lt = pd.DataFrame(res["lead_table"])
fig, ax1 = plt.subplots(figsize=(8, 3.2))
ax1.bar(lt["L"], 100 * lt["sms_share"], color="#c9d6ea", label="share of bookings reminded")
ax1.plot(lt["L"], 100 * lt["noshow"], "o-", color="#1f4e9c", ms=3, label="no-show rate")
ax1.set_xlabel("Lead time in days (30 = 30 or more)")
ax1.set_ylabel("%")
ax1.set_title("Reminders start at 3 days ahead, exactly where no-shows are already high")
ax1.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "nb03_sms_by_lead.png", dpi=150)
plt.show()

# %%
viz = [(k, *v) for k, v in res["estimates"].items()]
viz += [("AIPW, trimmed 0.05-0.95", *res["trimmed_0.05_0.95"]["aipw_pp"]),
        ("AIPW incl. outage days", *res["aipw_full_cohort_pp"]),
        ("Wald, per SMS (Design B)", *res["natural_experiment"]["wald_per_sms_pp"])]
viz = pd.DataFrame(viz, columns=["method", "effect_pp", "ci_low", "ci_high"])
print(viz.to_string(index=False))
fig, ax = plt.subplots(figsize=(6, 3))
yy = np.arange(len(viz))[::-1]
has_ci = viz["ci_low"].notna()
ax.errorbar(viz["effect_pp"][has_ci], yy[has_ci],
            xerr=[viz["effect_pp"][has_ci] - viz["ci_low"][has_ci], viz["ci_high"][has_ci] - viz["effect_pp"][has_ci]],
            fmt="o", color="#1f4e9c", capsize=2)
ax.plot(viz["effect_pp"][~has_ci], yy[~has_ci], "o", color="#1f4e9c")
ax.axvline(0, color="k", lw=0.7)
ax.set_yticks(yy)
ax.set_yticklabels(viz["method"])
ax.set_xlabel("SMS effect on no-show rate (percentage points)")
fig.tight_layout()
fig.savefig(FIG / "nb03_estimates.png", dpi=150)
plt.show()

# %% [markdown]
# Effect by group (AIPW, percentage points), and raw no-show rates on outage vs normal days:

# %%
t2 = [(f'Booked {b["band"]} ahead', b["n"], *b["aipw_pp"]) for b in res["by_band"]]
t2 += [(f'{g["group"]}-risk third ({g["baseline_noshow_pct"]}%)', g["n"], *g["aipw_pp"])
       for g in res["gate"] if g["dimension"].startswith("Baseline risk")]
print(pd.DataFrame(t2, columns=["group", "n", "effect", "ci_low", "ci_high"]).round(1).to_string(index=False))
print()
print("Natural experiment, raw rates by group and outage day (blackout = 1):")
print(pd.DataFrame(res["natural_experiment_table"]).to_string(index=False))
