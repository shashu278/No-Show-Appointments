# Lets this file find config.py, simcore.py and sms_common.py in the project folder,
# whether it runs as a script or cell by cell in the VS Code Interactive Window.
import sys, pathlib
try:
    _here = pathlib.Path(__file__).resolve().parent
except NameError:  # Interactive Window: no __file__, working folder is this file's folder
    _here = pathlib.Path.cwd()
sys.path.insert(0, str(_here if (_here / "config.py").exists() else _here.parent))

# %% [markdown]
# # 04 · Sensitivity of the reminder effect
#
# Tests how the reminder estimate holds up across repeated runs, possible hidden confounding and different choices of comparison days.
#
# **Input:** `sms_common.py`, `out/sms_results.json`  
# **Output:** `out/sms_sensitivity.json`, `out/natexp_adjusted.json`

# %% [markdown]
# ## Load the cohort and models
# `from sms_common import *` rebuilds the same cohort and cross-fitted models as notebook 03.

# %%
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from sms_common import *   # notebook 03 sections 0-3: cohort c, COV, T, Y, G, folds, e, mu0, mu1, tau_i, helpers
rng2 = np.random.default_rng(668)
R = json.load(open(f"{OUT}/sms_results.json"))
res = {}
base_est = cluster_ci(tau_i, G)
res["base_aipw_pp"] = pp(base_est)


# %% [markdown]
# ## Helper: one full AIPW run with new folds and a new seed

# %%
def lg(seed):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, force_row_wise=True, deterministic=True)


def aipw_run(Xm, Tm, Ym, Gm, seed, k=5):
    u = np.unique(Gm); r = np.random.default_rng(seed); r.shuffle(u)
    fold = pd.Series(np.arange(len(u)) % k, index=u).loc[Gm].values
    e_ = np.zeros(len(Tm)); m0 = np.zeros(len(Tm)); m1 = np.zeros(len(Tm))
    for f in range(k):
        fi, oi = np.where(fold != f)[0], np.where(fold == f)[0]
        e_[oi] = lg(seed).fit(Xm[fi], Tm[fi]).predict_proba(Xm[oi])[:, 1]
        for t, store in ((0, m0), (1, m1)):
            ii = fi[Tm[fi] == t]
            store[oi] = lg(seed).fit(Xm[ii], Ym[ii]).predict_proba(Xm[oi])[:, 1]
    return cluster_ci(aipw_scores(Tm, Ym, e_, m0, m1)[0], Gm)


# %% [markdown]
# ## Repeated runs and weekly estimates
# AIPW is rerun 20 times with new fold splits and seeds, and estimated separately for each week.

# %%
# ---------------- 1. iterations ----------------
reps = [aipw_run(X, T, Y, G, 2000 + i) for i in range(20)]
ests = np.array([r[0] for r in reps]) * 100
res["repeated_crossfit"] = {"n": 20, "mean": float(ests.mean()), "sd": float(ests.std(ddof=1)),
                            "min": float(ests.min()), "max": float(ests.max()),
                            "all_ci_exclude_zero": bool(all(r[2] < 0 for r in reps)),
                            "estimates": [round(float(x), 2) for x in ests]}
print("repeated crossfit", res["repeated_crossfit"])

wk = pd.cut(c["appt_date"], pd.to_datetime(["2016-04-28", "2016-05-08", "2016-05-23", "2016-06-05", "2016-06-09"]),
            labels=["29 Apr-6 May", "10-14 May", "24 May-3 Jun", "6-8 Jun"])
res["by_week"] = [dict(week=str(w), n=int((wk == w).sum()), aipw_pp=pp(cluster_ci(tau_i[(wk == w).values], G[(wk == w).values])))
                  for w in wk.cat.categories]
print(res["by_week"])

# %% [markdown]
# ## Tipping point for a hidden confounder
# Suppose an unmeasured trait raises no-show risk by γ points and is Δ more common among unreminded bookings. The estimate would then be biased by γ·Δ. The grid shows the corrected effect for each combination.

# %%
# ---------------- 2b. tipping point for a binary hidden confounder ----------------
# U raises no-show risk by gamma points (beyond measured covariates) and is more common among
# unreminded patients by delta (prevalence difference). Bias in AIPW = -gamma*delta, so the
# corrected effect = estimate + gamma*delta.
est, lo, hi = [100 * v for v in base_est[:3]]
grid = []
for delta in [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
    for gamma in [2, 4, 6, 8, 10, 15, 20]:
        grid.append(dict(delta=delta, gamma=gamma, corrected=round(est + gamma * delta, 2),
                         corrected_ci_upper=round(hi + gamma * delta, 2)))
res["tipping"] = {"estimate": est, "ci_upper": hi, "needed_gamma_x_delta_to_zero": round(-est, 2),
                  "needed_for_ci_to_include_zero": round(-hi, 2), "grid": grid}

# %%
print("Corrected effect (pp) by delta (rows) and gamma (columns):")
print(pd.DataFrame(res["tipping"]["grid"]).pivot(index="delta", columns="gamma", values="corrected").to_string())

# %% [markdown]
# ## Benchmarking against measured covariates
# Drops one group of measured covariates at a time and records how far the estimate moves. This gives a scale for how strong a hidden confounder would need to be.

# %%
# ---------------- 2c. benchmarking against measured confounders ----------------
groups = {"Lead time (lead, log lead)": ["lead", "log_lead"],
          "Bookings that day": ["same_day_bookings"],
          "Attendance history (4 vars)": ["pre_visits", "pre_noshows", "pre_any_noshow", "pre_days_since"],
          "Booking date": ["book_day_index"],
          "Neighbourhood": ["neigh_code"],
          "Demographics and health (8 vars)": ["Age", "male", "Scholarship", "Hypertension", "Diabetes",
                                               "Alcoholism", "Handicap"],
          "Booking time and weekdays (5 vars)": ["book_hour_sin", "book_hour_cos", "book_wday", "appt_wday", "mon_or_fri"]}
bench = []
for nm, cols in groups.items():
    keep = [k for k in COV if k not in cols]
    r_ = aipw_run(c[keep].values, T, Y, G, 2000)
    bench.append(dict(dropped=nm, aipw_pp=pp(r_), shift_pp=round(100 * r_[0] - res["repeated_crossfit"]["estimates"][0], 2)))
    print(bench[-1])
r_none = aipw_run(np.zeros((len(T), 1)) + rng2.normal(0, 1e-6, (len(T), 1)), T, Y, G, 2000)
bench.append(dict(dropped="All covariates (raw comparison)", aipw_pp=pp(r_none),
                  shift_pp=round(100 * r_none[0] - res["repeated_crossfit"]["estimates"][0], 2)))
res["benchmark"] = bench
res["benchmark_reference_pp"] = res["repeated_crossfit"]["estimates"][0]

# %% [markdown]
# ## AIPW vs the unadjusted natural experiment

# %%
# ---------------- 2d. design-based bound ----------------
ne = R["natural_experiment"]
wald, wlo, whi = ne["wald_per_sms_pp"]
se_a = (base_est[2] - base_est[1]) * 100 / 3.92
se_w = (whi - wlo) / 3.92
gap = est - wald
res["design_gap"] = {"aipw": est, "natural_experiment": wald, "gap": round(gap, 2),
                     "gap_ci": [round(gap - 1.96 * np.hypot(se_a, se_w), 2), round(gap + 1.96 * np.hypot(se_a, se_w), 2)]}
print(res["design_gap"])

# %% [markdown]
# ## Natural-experiment checks
# - Patient mix on outage days vs normal days.
# - Leaving out one outage day at a time.
# - Permutation placebo: seven random normal days relabelled as outage days, 1,000 times.
# - Comparing outage days only with nearby normal days.

# %%
# ---------------- 3. natural-experiment checks ----------------
full = df.copy()
c3 = full[full.lead >= 3]


def smd_unw(x, t):
    return (x[t == 1].mean() - x[t == 0].mean()) / np.sqrt((x[t == 1].var() + x[t == 0].var()) / 2)


bo = c3["blackout"].values
res["blackout_patient_mix"] = sorted([dict(covariate=k, smd=round(float(smd_unw(c3[k].values.astype(float), bo)), 3))
                                      for k in COV if k != "book_day_index"], key=lambda r: -abs(r["smd"]))
res["blackout_patient_mix_max"] = max(abs(r["smd"]) for r in res["blackout_patient_mix"])

blk = sorted(full.loc[full.blackout == 1, "appt_date"].unique())


def did_est(frame, flag):
    """Lead-day-matched (working minus blackout) for 3+ days, minus the same for 0-2 days."""
    out = []
    for cond in (frame.lead >= 3, frame.lead <= 2):
        f = frame[cond].assign(L=lambda x: x["lead"].clip(upper=60), B=flag[cond.values])
        g = f.groupby(["L", "B"])["y"].mean().unstack().dropna()
        w = f.groupby("L").size()[g.index]
        out.append(float(((g[0] - g[1]) * w).sum() / w.sum()))
    return out[0], out[1], out[0] - out[1]


loo = []
for d_ in blk:
    sub = full[full.appt_date != d_]
    itt, plc, did = did_est(sub, sub["blackout"].values)
    loo.append(dict(left_out=pd.Timestamp(d_).strftime("%d %b"), itt_pp=round(100 * itt, 2),
                    per_sms_pp=round(100 * itt / ne["uptake_active_days"], 2), did_pp=round(100 * did, 2)))
res["leave_one_day_out"] = loo
print(loo)

work = full[full.blackout == 0]
wdays = np.array(sorted(work["appt_date"].unique()))
true_itt, _, true_did = did_est(full, full["blackout"].values)
perm = []
for i in range(1000):
    fake = rng2.choice(wdays, 7, replace=False)
    flag = work["appt_date"].isin(fake).astype(int).values
    perm.append(did_est(work, flag)[2])
perm = np.array(perm)
res["permutation_placebo"] = {"n": 1000, "true_did_pp": round(100 * true_did, 2),
                              "placebo_mean_pp": round(100 * perm.mean(), 2), "placebo_sd_pp": round(100 * perm.std(), 2),
                              "placebo_p2.5": round(100 * np.percentile(perm, 2.5), 2),
                              "placebo_p97.5": round(100 * np.percentile(perm, 97.5), 2),
                              "p_value": float((np.abs(perm) >= abs(true_did)).mean())}
print(res["permutation_placebo"])

near = full[full.appt_date.isin(pd.to_datetime(["2016-05-10", "2016-05-11", "2016-05-12", "2016-05-14",
                                                 "2016-05-24", "2016-05-25"])) | (full.blackout == 1)]
itt_n, plc_n, did_n = did_est(near, near["blackout"].values)
res["nearby_days_only"] = {"days": "blackout days vs working days 10-14 and 24-25 May",
                           "itt_pp": round(100 * itt_n, 2), "placebo_0_2_pp": round(100 * plc_n, 2),
                           "per_sms_pp": round(100 * itt_n / ne["uptake_active_days"], 2)}
print(res["nearby_days_only"])
json.dump(res, open(f"{OUT}/sms_sensitivity.json", "w"), indent=1, default=float)

# %% [markdown]
# ## Placebo distribution
# Where the real outage days fall among 1,000 sets of random days.

# %%
import matplotlib.pyplot as plt
from config import FIG

fig, ax = plt.subplots(figsize=(6.5, 3))
ax.hist(100 * perm, bins=40, color="#bbbbbb", label="7 random working days, 1,000 times")
ax.axvline(100 * true_did, color="#c0504d", lw=2, label=f"real outage days ({100 * true_did:.1f})")
ax.set_xlabel("Difference-in-differences (percentage points)")
ax.set_ylabel("Count")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "nb04_placebo.png", dpi=150)
plt.show()

# %% [markdown]
# ## Regression-adjusted natural experiment
# Linear probability models with patient-clustered errors, adding controls step by step: lead-day fixed effects, appointment weekday, a linear date trend, and patient covariates. Each model is fitted on 3+-day bookings and, as a placebo, on 1–2-day bookings.

# %%
import json, os
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

from config import OUT
df = pd.read_pickle(f"{OUT}/clean.pkl")
day = df[df.lead >= 3].groupby("appt_date").SMS.mean()
df["blackout"] = df.appt_date.isin(day[day == 0].index).astype(int)
df["trend"] = (df.appt_date - pd.Timestamp("2016-04-29")).dt.days
df["L"] = df.lead.clip(upper=60)
uptake = df.loc[(df.lead >= 3) & (df.blackout == 0), "SMS"].mean()
specs = {
    "Lead-day matched only": "y ~ blackout + C(L)",
    "+ weekday": "y ~ blackout + C(L) + C(appt_wday)",
    "+ weekday + date trend": "y ~ blackout + C(L) + C(appt_wday) + trend",
    "+ weekday + trend + patient covariates": "y ~ blackout + C(L) + C(appt_wday) + trend + Age + male + Scholarship"
                                              " + Hypertension + Diabetes + Alcoholism + handicap_flag + prev_visits"
                                              " + prev_noshows + same_day_bookings",
}
rows = []
for nm, f in specs.items():
    r = {}
    for grp, cond in (("3+ days", df.lead >= 3), ("1-2 days (placebo)", (df.lead >= 1) & (df.lead <= 2))):
        d = df[cond]
        m = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": d["PatientId"]})
        b, (lo, hi) = m.params["blackout"], m.conf_int().loc["blackout"].values
        r[grp] = [round(100 * b, 2), round(100 * lo, 2), round(100 * hi, 2)]
    per = [round(-v / uptake, 2) for v in r["3+ days"]]
    rows.append(dict(spec=nm, blackout_effect_3plus=r["3+ days"], placebo_1_2=r["1-2 days (placebo)"],
                     per_sms=[per[0], per[2], per[1]]))
    print(rows[-1])
json.dump({"uptake": uptake, "rows": rows}, open(f"{OUT}/natexp_adjusted.json", "w"), indent=1)

# %% [markdown]
# ## Nearby working days with a bootstrap interval

# %%
# ---- nearby-days comparison with a patient bootstrap CI ----
near_days = pd.to_datetime(["2016-05-10", "2016-05-11", "2016-05-12", "2016-05-14", "2016-05-24", "2016-05-25"])


def did(frame):
    out = []
    for cond in (frame.lead >= 3, frame.lead <= 2):
        f = frame[cond].assign(L=lambda x: x.lead.clip(upper=60))
        g = f.groupby(["L", "blackout"]).y.mean().unstack().dropna()
        w = f.groupby("L").size()[g.index]
        out.append(((g[0] - g[1]) * w).sum() / w.sum())
    return out


near = df[df.appt_date.isin(near_days) | (df.blackout == 1)]
G = near.PatientId.values
u = np.unique(G)
pos = pd.Series(np.arange(len(G))).groupby(G).apply(np.array).to_dict()
rng = np.random.default_rng(1)
boot = np.array([did(near.iloc[np.concatenate([pos[x] for x in rng.choice(u, len(u))])]) for _ in range(300)]) * 100
est = did(near)[0] * 100
lo, hi = np.percentile(boot[:, 0] / uptake, [2.5, 97.5])
nearby = {"itt_pp": round(est, 2), "per_sms": [round(est / uptake, 2), round(lo, 2), round(hi, 2)]}
out = json.load(open(f"{OUT}/natexp_adjusted.json"))
out["nearby_days"] = nearby
json.dump(out, open(f"{OUT}/natexp_adjusted.json", "w"), indent=1)
print("nearby days", nearby)

# %% [markdown]
# ## AIPW vs the adjusted natural experiment
# The gap between the two designs, with an interval that combines both standard errors. Treating the lower end of the gap as the largest possible hidden bias gives a floor for the reminder effect.

# %%
sms_res = json.load(open(f"{OUT}/sms_results.json"))
a, alo, ahi = sms_res["estimates"]["AIPW (doubly robust)"]
w4, wlo, whi = json.load(open(f"{OUT}/natexp_adjusted.json"))["rows"][3]["per_sms"]
gap = a - w4
se = np.hypot((ahi - alo) / 3.92, (whi - wlo) / 3.92)
print(f"AIPW {a:.2f}   adjusted natural experiment {w4:.2f}")
print(f"gap {gap:.2f}   95% CI {gap - 1.96 * se:.2f} to {gap + 1.96 * se:.2f}")
print(f"effect left if the whole lower bound were hidden bias: {-(a - (gap - 1.96 * se)):.1f} points")
