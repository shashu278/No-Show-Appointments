# Lets this file find config.py, simcore.py and sms_common.py in the project folder,
# whether it runs as a script or cell by cell in the VS Code Interactive Window.
import sys, pathlib
try:
    _here = pathlib.Path(__file__).resolve().parent
except NameError:  # Interactive Window: no __file__, working folder is this file's folder
    _here = pathlib.Path.cwd()
sys.path.insert(0, str(_here if (_here / "config.py").exists() else _here.parent))

# %% [markdown]
# # 08 · Reminders and overbooking together
#
# Combines the reminder effect with the booking rule: who should get a reminder, and how the schedule should account for it.
#
# **Input:** `sms_common.py`, outputs of notebook 02, `data/Data.csv`  
# **Output:** `out/integration.json`, `out/integration_policies.csv`

# %% [markdown]
# ## Load the cohort and AIPW scores
# Each SMS is costed at $0.05.

# %%
import os
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm

from sms_common import *   # notebook 03 sections 0-3: cohort c, cross-fitted e, mu0, mu1, AIPW scores tau_i
import simcore as sc

SEED = 668
SMS_COST = 0.05    # $ per message (assumed; negligible next to slot costs)
psi = tau_i
c["psi"], c["mu0"], c["log_lead_"] = psi, mu0, np.log1p(c["lead"])

# %% [markdown]
# ## DR-learner: who benefits from a reminder
# Each booking's AIPW score is regressed on log lead time and baseline no-show risk, with patient-clustered errors. Predicted effects are capped at zero. A cross-fitted version is used to evaluate targeting on held-out patients.

# %%
# ---------------- 1. DR-learner ----------------
Z = sm.add_constant(c[["log_lead_", "mu0"]])
dr = sm.OLS(c["psi"], Z).fit(cov_type="cluster", cov_kwds={"groups": c["PatientId"]})
coef = {k: [float(dr.params[k]), float(dr.conf_int().loc[k, 0]), float(dr.conf_int().loc[k, 1])] for k in Z.columns}
print(dr.summary().tables[1])
c["tau_hat"] = np.minimum(dr.predict(Z), 0.0)          # reminders are not allowed to raise no-shows

# cross-fitted version for honest targeting evaluation
u = np.unique(G); r = np.random.default_rng(SEED); r.shuffle(u)
fold = pd.Series(np.arange(len(u)) % 5, index=u).loc[G].values
c["tau_cf"] = 0.0
for k in range(5):
    m = sm.OLS(c.loc[fold != k, "psi"], Z[fold != k]).fit()
    c.loc[fold == k, "tau_cf"] = np.minimum(m.predict(Z[fold == k]), 0.0)

# %% [markdown]
# ## Checking the linear fit
# Average AIPW score in each lead band × risk third, next to the DR-learner's prediction.

# %%
# cell table: pseudo-outcome means by lead band x baseline-risk third (checks the linear fit)
c["band"] = pd.cut(c["lead"], [2, 6, 21, 30, 999], labels=["3-6", "7-21", "22-30", "31+"])
c["risk3"] = pd.qcut(c["mu0"], 3, labels=["Low", "Medium", "High"])
cells = []
for (b, rk), g in c.groupby(["band", "risk3"], observed=True):
    ii = g.index.values
    est = cluster_ci(psi[ii], G[ii])
    cells.append(dict(band=str(b), risk=str(rk), n=len(ii), aipw_pp=[round(100 * x, 2) for x in est[:3]],
                      dr_learner_pp=round(100 * float(c.loc[ii, "tau_hat"].mean()), 2)))
print(pd.DataFrame(cells).to_string())

# %% [markdown]
# ## Targeting half the messages
# No-shows prevented per 100 messages when reminders go to the highest-risk half, the highest predicted-uplift half, or a random half.

# %%
# targeting efficiency (held-out): remind half of eligible bookings
half = len(c) // 2
tgt = {}
for nm, score in [("Uplift (largest predicted reduction)", c["tau_cf"].values),
                  ("Risk (highest no-SMS risk)", -c["mu0"].values),
                  ("Random", np.random.default_rng(1).random(len(c)))]:
    sel = np.argsort(score)[:half]
    est = cluster_ci(psi[sel], G[sel])
    tgt[nm] = {"prevented_per_100_sms": round(-100 * est[0], 2),
               "ci": [round(-100 * est[2], 2), round(-100 * est[1], 2)]}
alln = cluster_ci(psi, G)
tgt["Everyone eligible (100%)"] = {"prevented_per_100_sms": round(-100 * alln[0], 2),
                                   "ci": [round(-100 * alln[2], 2), round(-100 * alln[1], 2)]}
print(tgt)

# %% [markdown]
# ## Two probabilities per booking
# Each booking gets a no-show probability without a reminder and one with a reminder, anchored on its calibrated probability for the SMS status it actually had. Bookings made 0–2 days ahead keep the same probability for both.

# %%
# ---------------- 2. two probabilities per booking ----------------
key = c[["AppointmentID", "tau_hat"]]
te = pd.read_pickle(f"{OUT}/test_probs.pkl")
ca = pd.read_pickle(f"{OUT}/calib_probs.pkl")
info = df[["AppointmentID", "SMS", "lead"]]


def two_probs(frame, scale=1.0):
    f = frame.drop(columns=[k for k in ["lead"] if k in frame]).merge(info, on="AppointmentID").merge(key, on="AppointmentID", how="left")
    f["elig"] = (f["lead"] >= 3).astype(int)
    f["tau"] = f["tau_hat"].fillna(0.0) * f["elig"] * scale
    f["p0"] = np.where(f["SMS"] == 1, f["p_cal"] - f["tau"], f["p_cal"]).clip(0.005, 0.995)
    f["p1"] = (f["p0"] + f["tau"]).clip(0.005, 0.995)
    return f


# %% [markdown]
# ## Policies
# `assign` decides who receives a reminder: none, the 2016 pattern, everyone eligible, or half chosen by uplift, risk or at random. The scheduler sees either reminder-aware or reminder-blind probabilities. Attendance is simulated with one random number per patient, so anyone who attends without a reminder also attends with one.

# %%
# ---------------- 3. policies ----------------
P = sc.BASE


def assign(days, rule, budget=0.5):
    """Return copies of days with q_true (attendance prob under the SMS assignment), q_aware
    (what an SMS-aware scheduler sees) and q_blind (no-reminder probabilities), plus SMS count."""
    out = []
    for d in days:
        d = dict(d)
        e = d["elig"] == 1
        if rule == "none":
            T = np.zeros_like(e, dtype=int)
        elif rule == "observed":
            T = d["SMS"].astype(int)
        elif rule == "all":
            T = e.astype(int)
        else:
            T = np.zeros(len(e), dtype=int)
            idx = np.where(e)[0]
            k = int(round(budget * len(idx)))
            if rule == "uplift":
                score = d["tau"][idx]                       # most negative first
            elif rule == "risk":
                score = -d["p0"][idx]
            else:
                score = np.random.default_rng(d["rng_seed"] + 11).random(len(idx))
            T[idx[np.argsort(score, kind="stable")[:k]]] = 1
        p = np.where(T == 1, d["p1"], d["p0"])
        d["q_true"] = 1 - p; d["q_aware"] = 1 - p; d["q_blind"] = 1 - d["p0"]
        d["n_sms"] = int(T.sum()); d["noshow_rate"] = float(p.mean())
        out.append(d)
    return out


cols = ("p0", "p1", "tau", "elig", "SMS")


def scenario(scale, label, tune_days_cache={}):
    tw, cw = two_probs(te, scale), two_probs(ca, scale)
    tdays = sc.make_days(cw, 2000, SEED, extra_cols=cols)
    edays = sc.make_days(tw, 5000, SEED + 1, extra_cols=cols)
    pol = [("1. No reminders + flat 20%", "none", "flat", None),
           ("2. Current SMS practice + flat 20%", "observed", "flat", None),
           ("3. Current SMS practice + PB rule", "observed", "pb", "q_aware"),
           ("4. Remind all eligible + flat 20%", "all", "flat", None),
           ("5. Remind all eligible + PB rule ignoring reminders", "all", "pb", "q_blind"),
           ("6. Remind all eligible + PB rule using reminders (integrated)", "all", "pb", "q_aware"),
           ("7. Remind 50%, chosen by uplift + PB rule (integrated)", "uplift", "pb", "q_aware"),
           ("8. Remind 50%, chosen by risk + PB rule (integrated)", "risk", "pb", "q_aware"),
           ("9. Remind 50%, chosen at random + PB rule (integrated)", "random", "pb", "q_aware")]
    rows, ref = [], None
    tuned = {}
    for nm, rule, sched, prob in pol:
        ed = assign(edays, rule)
        if sched == "pb":
            tk = (rule, prob)
            if tk not in tuned:
                # tune on calibration days with the SMS-aware view (blind policy reuses the aware tuning)
                best, _ = sc.tune(P, assign(tdays, rule), prob="q_aware", attendance="simulated", q_true="q_true")
                tuned[tk] = best
                tuned[(rule, "q_blind")] = best
            best = tuned[tk]
            dfr = sc.simulate(P, ed, "pb", *best, prob=prob, attendance="simulated", q_true="q_true")
        else:
            best = None
            dfr = sc.simulate(P, ed, "flat", attendance="simulated", q_true="q_true")
        smr = sc.summarise(P, dfr)
        n_sms = np.array([d["n_sms"] for d in ed])
        cost = smr["_cost"] + SMS_COST * n_sms
        if ref is None:
            ref = cost
        pdiff = sc.paired_ci(cost, ref)
        noshow_booked = (dfr["booked"] - dfr["arrived"]).sum() / dfr["booked"].sum()
        rows.append(dict(effect=label, policy=nm, tuned=str(best), sms_per_session=float(n_sms.mean()),
                         noshow_rate_queue=float(np.mean([d["noshow_rate"] for d in ed])),
                         noshow_rate_booked=float(noshow_booked), booked=smr["booked"], arrived=smr["arrived"],
                         utilisation=smr["utilisation"], mean_wait=smr["mean_wait"], overtime=smr["overtime"],
                         p95_overtime=smr["p95_overtime"], cost=float(cost.mean()), meets_caps=smr["meets_caps"],
                         vs_policy1=pdiff, _cost=cost))
        print(f"{label:22s} {nm:62s} {best} sms {n_sms.mean():5.1f} util {smr['utilisation']:.3f} "
              f"wait {smr['mean_wait']:5.2f} ot {smr['overtime']:5.2f} cost {cost.mean():7.1f} caps {smr['meets_caps']}")
    # key paired comparisons
    by = {r["policy"][:2].strip(". "): r for r in rows}
    comps = {"6 vs 5 (using reminders in scheduling)": sc.paired_ci(by["6"]["_cost"], by["5"]["_cost"]),
             "6 vs 4 (integrated vs remind-all + flat)": sc.paired_ci(by["6"]["_cost"], by["4"]["_cost"]),
             "6 vs 2 (integrated vs current practice)": sc.paired_ci(by["6"]["_cost"], by["2"]["_cost"]),
             "3 vs 2 (PB vs flat at current SMS)": sc.paired_ci(by["3"]["_cost"], by["2"]["_cost"]),
             "7 vs 8 (uplift vs risk targeting)": sc.paired_ci(by["7"]["_cost"], by["8"]["_cost"]),
             "7 vs 9 (uplift vs random targeting)": sc.paired_ci(by["7"]["_cost"], by["9"]["_cost"])}
    for r_ in rows:
        r_.pop("_cost")
    return rows, comps


# %% [markdown]
# ## Three effect scenarios
# The estimated reminder effect, a conservative version (×0.78), and zero effect.

# %%
all_rows, all_comps = [], {}
for scale, label in [(1.0, "AIPW effect"), (4.19 / 5.35, "Conservative (x0.78)"), (0.0, "Zero effect")]:
    rr, cc = scenario(scale, label)
    all_rows += rr; all_comps[label] = cc
    print(label, cc)

res = {"dr_learner_coef": coef, "cells": cells, "targeting_heldout": tgt,
       "tau_hat_summary": {"mean_pp": float(100 * c["tau_hat"].mean()),
                           "p10_pp": float(100 * np.percentile(c["tau_hat"], 10)),
                           "p90_pp": float(100 * np.percentile(c["tau_hat"], 90))},
       "policies": all_rows, "comparisons": all_comps, "sms_cost_assumed": SMS_COST}
json.dump(res, open(f"{OUT}/integration.json", "w"), indent=1, default=float)
pd.DataFrame(all_rows).drop(columns=["vs_policy1"]).to_csv(f"{OUT}/integration_policies.csv", index=False)

# %% [markdown]
# ## Policy comparison

# %%
import matplotlib.pyplot as plt
from config import FIG

t5 = pd.DataFrame(all_rows)
t5 = t5[t5.effect == "AIPW effect"].copy()
t5["vs_current"] = t5.cost - t5[t5.policy.str.startswith("2.")].cost.iloc[0]
print(t5[["policy", "sms_per_session", "mean_wait", "cost", "vs_current", "meets_caps"]].round(1).to_string(index=False))
fig, ax = plt.subplots(figsize=(7.5, 3.4))
labs = [p_[3:] for p_ in t5.policy][::-1]
ax.barh(labs, t5.vs_current[::-1], color=["#1f4e9c" if ok else "#dddddd" for ok in t5.meets_caps[::-1]],
        edgecolor="#555555")
ax.axvline(0, color="k", lw=0.7)
ax.set_xlabel("Cost vs current practice ($/session); grey = breaks a cap")
ax.tick_params(axis="y", labelsize=7)
fig.tight_layout()
fig.savefig(FIG / "nb08_policies.png", dpi=150)
plt.show()
for lab, cc in all_comps.items():
    print(lab, "| integrated vs current:", [round(x, 1) for x in cc["6 vs 2 (integrated vs current practice)"]])
