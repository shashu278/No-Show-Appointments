# Lets this file find config.py, simcore.py and sms_common.py in the project folder,
# whether it runs as a script or cell by cell in the VS Code Interactive Window.
import sys, pathlib
try:
    _here = pathlib.Path(__file__).resolve().parent
except NameError:  # Interactive Window: no __file__, working folder is this file's folder
    _here = pathlib.Path.cwd()
sys.path.insert(0, str(_here if (_here / "config.py").exists() else _here.parent))

# %% [markdown]
# # 07 · Sensitivity of the simulation
#
# Changes one simulation assumption at a time and records how each policy performs. Every row is labelled **OBSERVED** (real 2016 attendance replayed) or **SIMULATED** (attendance drawn from probabilities, used only where the data cannot answer the question).
#
# **Input:** outputs of notebooks 01 and 02, `data/Data.csv`  
# **Output:** `out/sim_sensitivity_full.csv`, `out/sim_sensitivity_meta.json`

# %% [markdown]
# ## Setup
# Uses the setting chosen in notebook 05 (s = 0, α = 0.30). Tuning uses 2,000 calibration-week sessions and evaluation uses 5,000 test-week sessions.

# %%
import json
import warnings
from dataclasses import replace
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import simcore as sc

warnings.filterwarnings("ignore")
OUT = sc.OUT
SEED = 668
NT, NE = 2000, 5000
te = pd.read_pickle(f"{OUT}/test_probs.pkl")
ca = pd.read_pickle(f"{OUT}/calib_probs.pkl")
B = sc.BASE
S0, A0 = 0, 0.30
rows = []


# %% [markdown]
# ## The `run` helper
# For one scenario it simulates one patient per slot, flat overbooking at several percentages, the proposed rule with the notebook 05 setting (**PB fixed**), and the rule re-tuned for that scenario (**PB retuned**).

# %%
def run(tag, value, p, tdays, edays, attendance="observed", q_true="q_cal", prob="q_cal", retune=True,
        c_idle=None, flats=(0.20,), pairing="low-low"):
    res = {}
    res["One per slot"] = sc.summarise(p, sc.simulate(p, edays, "single", attendance=attendance, q_true=q_true), c_idle)
    for f in flats:
        res[f"Flat {int(f * 100)}%"] = sc.summarise(p, sc.simulate(p, edays, "flat", attendance=attendance,
                                                                   q_true=q_true, pct=f), c_idle)
    res["PB fixed"] = sc.summarise(p, sc.simulate(p, edays, "pb", S0, A0, prob, attendance, q_true, pairing=pairing), c_idle)
    best = None
    if retune:
        best, _ = sc.tune(p, tdays, prob, attendance, q_true, c_idle_slot=c_idle, pairing=pairing)
        if best is not None:
            res["PB retuned"] = sc.summarise(p, sc.simulate(p, edays, "pb", *best, prob, attendance, q_true, pairing=pairing), c_idle)
    flat_key = "Flat 20%" if "Flat 20%" in res else list(res)[1]
    for pol, sm in res.items():
        d = sc.paired_ci(sm["_cost"], res[flat_key]["_cost"]) if pol.startswith("PB") else (None, None, None)
        rows.append(dict(scenario=tag, value=value, attendance=attendance.upper(), policy=pol,
                         tuned=str(best) if pol == "PB retuned" else (f"({S0}, {A0})" if pol == "PB fixed" else ""),
                         vs_flat20=d[0], vs_flat20_lo=d[1], vs_flat20_hi=d[2], **sc.clean(sm)))
    pb = res.get("PB retuned", res["PB fixed"])
    print(f"{tag:28s} {str(value):10s} flat {res[flat_key]['cost']:7.1f} caps={res[flat_key]['meets_caps']!s:5s} "
          f"| fixed {res['PB fixed']['cost']:7.1f} caps={res['PB fixed']['meets_caps']!s:5s} "
          f"| retuned {pb['cost']:7.1f} {best}")


# %% [markdown]
# ## Simulator assumptions, one at a time
# Consultation length and spread, punctuality, session length, queue size, costs and limits, all with observed attendance.

# %%
base_t = sc.make_days(ca, NT, SEED)
base_e = sc.make_days(te, NE, SEED + 1)

# ---- 1. one-way sensitivity on simulator assumptions (OBSERVED attendance) ----
for v in [13.4, 15.4, 17.4, 19.4, 21.4]:
    run("Consultation mean (min)", v, replace(B, serv_mean=v), base_t, base_e)
for v in [0.5, 1.0, 1.5]:
    run("Consultation spread (x Hangu SD)", v, replace(B, serv_sd_mult=v), base_t, base_e)
for v in [-15, -10, -5, 0, 5]:
    run("Arrival offset mean (min)", v, replace(B, arr_mu=v), base_t, base_e)
for v in [3, 6, 10]:
    run("Arrival offset SD (min)", v, replace(B, arr_sd=v), base_t, base_e)
for v in [7.35, 14.70, 29.40]:
    run("Overtime cost ($/min)", v, replace(B, c_over=v), base_t, base_e)
for v in [98, 196, 392]:
    run("Idle slot cost ($)", v, B, base_t, base_e, c_idle=v)
for w, o in [(5, 10), (10, 15), (15, 20)]:
    run("Caps (wait, overtime)", f"{w}, {o}", replace(B, cap_wait=w, cap_over=o), base_t, base_e)
for slots in [12, 16, 24]:
    p = replace(B, slots=slots, queue=2 * slots)
    run("Session size (slots)", slots, p, sc.make_days(ca, NT, SEED, queue=2 * slots),
        sc.make_days(te, NE, SEED + 1, queue=2 * slots))
for qn in [20, 24, 32, 48]:
    p = replace(B, queue=qn)
    run("Requests per session", qn, p, sc.make_days(ca, NT, SEED, queue=qn), sc.make_days(te, NE, SEED + 1, queue=qn))


# %% [markdown]
# ## Miscalibrated probabilities
# The rule sees no-show odds multiplied by a factor while real attendance stays the same. The rule is deliberately not re-tuned.

# %%
# ---- 2. miscalibration (OBSERVED attendance): the policy sees distorted probabilities ----
def distort(days, k):
    out = []
    for d in days:
        d = dict(d); pns = 1 - d["q_cal"]; o = pns / (1 - pns) * k
        d["q_dist"] = 1 - o / (1 + o); out.append(d)
    return out


for k in [0.5, 0.67, 1.0, 1.5, 2.0]:
    run("Miscalibration (no-show odds x)", k, B, distort(base_t, 1.0), distort(base_e, k), prob="q_dist",
        retune=False)


# %% [markdown]
# ## Clinic no-show rate and real subgroups
# - `find_k` scales every patient's no-show odds so the clinic average is between 10% and 45%; attendance is then simulated.
# - Validation rows compare simulated and observed attendance at the real rate.
# - Real lead-time subgroups are replayed with observed attendance.

# %%
# ---- 3. clinic no-show rate (SIMULATED attendance from shifted calibrated probabilities) ----
def shift(days, k):
    out = []
    for d in days:
        d = dict(d); pns = 1 - d["q_cal"]; o = pns / (1 - pns) * k
        d["q_shift"] = 1 - o / (1 + o); out.append(d)
    return out


def find_k(target, pool):
    pns = pool["p_cal"].values
    lo, hi = 0.01, 50.0
    for _ in range(60):
        k = np.sqrt(lo * hi); m = (pns * k / (1 - pns + pns * k)).mean()
        lo, hi = (k, hi) if m < target else (lo, k)
    return k


rate_rows = []
for target in [0.10, 0.15, 0.20, 0.26, 0.35, 0.45]:
    k = find_k(target, te)
    td, ed = shift(base_t, k), shift(base_e, k)
    run("Clinic no-show rate", f"{int(target * 100)}%", B, td, ed, attendance="simulated", q_true="q_shift",
        prob="q_shift", flats=(0.10, 0.20, 0.30))
# validation: at the real rate, simulated attendance should reproduce the observed replay
run("Validation: real rate", "observed", B, base_t, base_e, attendance="observed", flats=(0.10, 0.20, 0.30))
run("Validation: real rate", "simulated", B, base_t, base_e, attendance="simulated", q_true="q_cal",
    flats=(0.10, 0.20, 0.30))

# real subgroups (OBSERVED attendance): sessions made only of short- or long-lead bookings
for nm, cond in [("1-6 days ahead", (te.lead <= 6)), ("7-21 days ahead", (te.lead >= 7) & (te.lead <= 21)),
                 ("22+ days ahead", te.lead >= 22)]:
    cc = ca.merge(pd.read_pickle(f"{OUT}/clean.pkl")[["AppointmentID", "lead"]], on="AppointmentID")
    ccond = {"1-6 days ahead": cc.lead <= 6, "7-21 days ahead": (cc.lead >= 7) & (cc.lead <= 21),
             "22+ days ahead": cc.lead >= 22}[nm]
    run("Booking mix (real subgroups)", f"{nm} ({te[cond].y.mean():.0%})", B, sc.make_days(cc[ccond], NT, SEED),
        sc.make_days(te[cond], NE, SEED + 1), flats=(0.10, 0.20, 0.30))


# %% [markdown]
# ## Value of a better model
# Scores are moved toward the true outcome to mimic models with AUROC 0.65–0.90, recalibrated, and replayed with two ways of pairing patients in double-booked slots. This is a hypothetical exercise about what richer data could be worth.

# %%
# ---- 4. value of better prediction (HYPOTHETICAL, OBSERVED attendance) ----
# Sharpen scores with the true outcome to emulate a model with higher AUROC, then recalibrate with
# Platt on the calibration week (built the same way). Answers: how much would a better model be worth?
def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6); return np.log(x / (1 - x))


sharp = []


def sharpen(k, frame):
    return logit(frame.p_cal.values) + k * (2 * frame.y.values - 1)


for target in [0.60, 0.65, 0.70, 0.80, 0.90]:
    lo, hi = 0.0, 5.0
    for _ in range(40):
        k = (lo + hi) / 2
        lo, hi = (k, hi) if roc_auc_score(te.y, sharpen(k, te)) < target else (lo, k)
    k = 0.0 if target == 0.60 else k
    lr = LogisticRegression(C=1e6).fit(sharpen(k, ca).reshape(-1, 1), ca.y.values)
    ca2 = ca.assign(p_cal=lr.predict_proba(sharpen(k, ca).reshape(-1, 1))[:, 1])
    te2 = te.assign(p_cal=lr.predict_proba(sharpen(k, te).reshape(-1, 1))[:, 1])
    auc = roc_auc_score(te2.y, te2.p_cal)
    td, ed = sc.make_days(ca2, NT, SEED), sc.make_days(te2, NE, SEED + 1)
    for pr in ["low-low", "low-high"]:
        run(f"Model AUROC (hypothetical), pairing {pr}", f"{auc:.2f}", B, td, ed, pairing=pr)
    sharp.append(dict(target=target, k=k, auroc=auc, p5=float(np.percentile(te2.p_cal, 5)),
                      p95=float(np.percentile(te2.p_cal, 95))))

out = pd.DataFrame(rows)
out.to_csv(f"{OUT}/sim_sensitivity_full.csv", index=False)
json.dump({"sharpening": sharp}, open(f"{OUT}/sim_sensitivity_meta.json", "w"), indent=1)
print("rows", len(out))

# %% [markdown]
# ## Summary table (* = breaks a limit)

# %%
import matplotlib.pyplot as plt
from config import FIG

T4 = [("Base case", "Consultation mean (min)", 17.4), ("Consultation mean 19.4 min", "Consultation mean (min)", 19.4),
      ("Consultation mean 21.4 min", "Consultation mean (min)", 21.4),
      ("Consultation SD x1.5", "Consultation spread (x Hangu SD)", 1.5),
      ("Patients 5 min late on average", "Arrival offset mean (min)", 5),
      ("Model odds x1.5 (overstated)", "Miscalibration (no-show odds x)", 1.5),
      ("Caps 5 / 10 min", "Caps (wait, overtime)", "5, 10"),
      ("Bookings 7-21 days ahead", "Booking mix (real subgroups)", "7-21 days ahead (27%)"),
      ("Bookings 22+ days ahead", "Booking mix (real subgroups)", "22+ days ahead (29%)"),
      ("Bookings 1-6 days ahead", "Booking mix (real subgroups)", "1-6 days ahead (22%)")]
t4 = []
for lab, scn, val in T4:
    cell = {"setting": lab}
    for pol_ in ["Flat 20%", "PB fixed", "PB retuned"]:
        r = out[(out.scenario == scn) & (out.value.astype(str) == str(val)) & (out.policy == pol_)]
        cell[pol_] = "--" if r.empty else f"${r.cost.iloc[0]:,.0f}" + ("" if r.meets_caps.iloc[0] else "*")
    t4.append(cell)
print(pd.DataFrame(t4).to_string(index=False))

# %% [markdown]
# ## Savings from a better model, by pairing scheme

# %%
au = out[out.scenario.str.startswith("Model AUROC") & (out.policy == "PB retuned")].copy()
au["pairing"] = au.scenario.str.split("pairing ").str[1]
fig, ax = plt.subplots(figsize=(6, 3))
for pr, g in au.groupby("pairing"):
    ax.plot(g.value.astype(float), -g.vs_flat20, "o-", label=f"pairing {pr}")
ax.axhline(0, color="k", lw=0.7)
ax.set_xlabel("Model AUROC (hypothetical)")
ax.set_ylabel("Saving vs flat 20% ($/session)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "nb07_better_models.png", dpi=150)
plt.show()
