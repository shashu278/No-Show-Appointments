# Lets this file find config.py, simcore.py and sms_common.py in the project folder,
# whether it runs as a script or cell by cell in the VS Code Interactive Window.
import sys, pathlib
try:
    _here = pathlib.Path(__file__).resolve().parent
except NameError:  # Interactive Window: no __file__, working folder is this file's folder
    _here = pathlib.Path.cwd()
sys.path.insert(0, str(_here if (_here / "config.py").exists() else _here.parent))

# %% [markdown]
# # 06 · Repeated experiments
#
# Repeats the prediction and simulation steps with different time windows, folds, seeds and sessions to check that the results are stable.
#
# **Input:** outputs of notebooks 01, 02 and 05  
# **Output:** `out/iterations.json`, `out/sim_replications.csv`, `out/window_fix.json`

# %% [markdown]
# ## Imports
# `simcore.py` is a parameterised version of the notebook 05 simulator.

# %%
import json
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import simcore as sc

warnings.filterwarnings("ignore")
OUT = sc.OUT
SEED = 668
M_PRIOR = 3
out = {}

# %% [markdown]
# ## Check that `simcore.py` matches notebook 05
# Runs three policies on the same sessions as notebook 05; the results should be identical.

# %%
# ---------------- A. reproduce 03 ----------------
te = pd.read_pickle(f"{OUT}/test_probs.pkl")
ca = pd.read_pickle(f"{OUT}/calib_probs.pkl")
prev = pd.read_csv(f"{OUT}/sim_main.csv")
days = sc.make_days(te, 5000, SEED + 1)
p = sc.BASE
chk = {"single": sc.summarise(p, sc.simulate(p, days, "single")),
       "flat20": sc.summarise(p, sc.simulate(p, days, "flat")),
       "pb": sc.summarise(p, sc.simulate(p, days, "pb", 0, 0.30))}
ref = dict(zip(["single", "flat20", "pb"], [prev.iloc[0], prev.iloc[1], prev.iloc[4]]))
out["simcore_check"] = {k: {"simcore_cost": round(chk[k]["cost"], 4), "03_cost": round(float(ref[k]["cost"]), 4),
                            "simcore_util": round(chk[k]["utilisation"], 6), "03_util": round(float(ref[k]["utilisation"]), 6)}
                        for k in chk}
print("simcore check", out["simcore_check"])

# %% [markdown]
# ## Shared pieces for retraining
# The same features and LightGBM settings as notebook 02, plus Platt calibration, ECE, patient folds and the Empirical Bayes history rate.

# %%
# ---------------- B. prediction iterations ----------------
df = pd.read_pickle(f"{OUT}/clean.pkl")
adv = df[df.track == "advance"].copy()
FEATS = ["lead", "log_lead", "book_hour_sin", "book_hour_cos", "book_wday", "appt_wday", "mon_or_fri",
         "same_day_bookings", "Age", "male", "Scholarship", "Hypertension", "Diabetes", "Alcoholism",
         "handicap_flag", "Handicap", "SMS", "prev_visits", "prev_noshows", "days_since_prev",
         "last_noshow", "roll3_rate", "has_history", "eb_rate", "neigh_rate"]


def lgbm(seed=SEED):
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, force_row_wise=True, deterministic=True)


def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6); return np.log(x / (1 - x))


def platt(s, y):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(s).reshape(-1, 1), y)
    return lambda q: lr.predict_proba(logit(q).reshape(-1, 1))[:, 1]


def ece(y, pr, bins=10):
    idx = np.clip(np.digitize(pr, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return sum((idx == b).sum() / len(y) * abs(y[idx == b].mean() - pr[idx == b].mean())
               for b in range(bins) if (idx == b).any())


def patient_folds(pid, k, seed):
    u = np.unique(pid); r = np.random.default_rng(seed); r.shuffle(u)
    f = pd.Series(np.arange(len(u)) % k, index=u)
    return f.loc[pid].values


def add_eb(train, others, seed=SEED):
    """Empirical-Bayes history with an out-of-fold neighbourhood rate inside training."""
    train = train.copy(); g = train["y"].mean()
    fold = patient_folds(train["PatientId"].values, 5, seed)
    nr = np.zeros(len(train))
    for k in range(5):
        m = fold == k
        rate = train[~m].groupby("Neighbourhood")["y"].mean()
        nr[m] = train.loc[m, "Neighbourhood"].map(rate).fillna(g).values
    train["neigh_rate"] = nr
    full = train.groupby("Neighbourhood")["y"].mean()
    res = [train]
    for o in others:
        o = o.copy(); o["neigh_rate"] = o["Neighbourhood"].map(full).fillna(g); res.append(o)
    for r in res:
        r["eb_rate"] = (r["prev_noshows"] + M_PRIOR * r["neigh_rate"]) / (r["prev_visits"] + M_PRIOR)
    return res


# %% [markdown]
# ## Rolling time windows
# The full train → calibrate → test procedure is repeated in three successive windows, with test weeks ending 24 May, 3 June and 8 June.

# %%
WINDOWS = {
    "W1": ("2016-05-12", "2016-05-17", "2016-05-24"),
    "W2": ("2016-05-19", "2016-05-25", "2016-06-03"),
    "W3 (main)": ("2016-05-24", "2016-05-31", "2016-06-08"),
}
win_rows, win_probs = [], {}
for name, (t_end, c_end, s_end) in WINDOWS.items():
    d = adv["appt_date"]
    tr0 = adv[d <= t_end]; ca0 = adv[(d > t_end) & (d <= c_end)]; te0 = adv[(d > c_end) & (d <= s_end)]
    tr0, ca0, te0 = add_eb(tr0, [ca0, te0])
    m = lgbm().fit(tr0[FEATS].values, tr0["y"].values)
    s_ca, s_te = m.predict_proba(ca0[FEATS].values)[:, 1], m.predict_proba(te0[FEATS].values)[:, 1]
    cal = platt(s_ca, ca0["y"].values); p_te = np.clip(cal(s_te), 1e-4, 1 - 1e-4)
    # out-of-fold calibration on the calibration week, used for tuning the overbooking rule
    fca = patient_folds(ca0["PatientId"].values, 5, SEED); p_ca = np.zeros(len(ca0))
    for k in range(5):
        mk = fca == k
        p_ca[mk] = platt(s_ca[~mk], ca0["y"].values[~mk])(s_ca[mk])
    yt = te0["y"].values
    win_rows.append(dict(window=name, train=f"29 Apr-{t_end[5:]}", calib=f"to {c_end[5:]}", test=f"to {s_end[5:]}",
                         n_train=len(tr0), n_test=len(te0), train_days=tr0.appt_date.nunique(),
                         test_days=te0.appt_date.nunique(), test_rate=float(yt.mean()),
                         test_sms_share=float(te0["SMS"].mean()),
                         auroc=roc_auc_score(yt, p_te), pr_auc=average_precision_score(yt, p_te),
                         brier=brier_score_loss(yt, p_te), ece_raw=ece(yt, s_te), ece_cal=ece(yt, p_te),
                         mean_raw=float(s_te.mean()), mean_cal=float(p_te.mean())))
    win_probs[name] = (ca0.assign(p_cal=np.clip(p_ca, 1e-4, 1 - 1e-4)), te0.assign(p_cal=p_te))
    print(win_rows[-1])
out["rolling_windows"] = win_rows

# %% [markdown]
# ## Repeated cross-validation and training seeds
# Five repeats of grouped five-fold cross-validation, and ten training seeds on the main split.

# %%
# repeated grouped CV on the main training window: 5 repeats x 5 folds, LightGBM vs logistic
tr = adv[adv.appt_date <= "2016-05-24"]
rep = []
for r in range(5):
    fold = patient_folds(tr["PatientId"].values, 5, 100 + r)
    for k in range(5):
        a, b = tr[fold != k], tr[fold == k]
        a, b = add_eb(a, [b], seed=100 + r)
        for nm, mdl in [("LightGBM", lgbm(100 + r)),
                        ("Logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)))]:
            pr = mdl.fit(a[FEATS].values, a["y"].values).predict_proba(b[FEATS].values)[:, 1]
            rep.append(dict(repeat=r, fold=k, model=nm, auroc=roc_auc_score(b["y"], pr)))
rep = pd.DataFrame(rep)
out["repeated_cv"] = {m: {"mean": float(g.auroc.mean()), "sd": float(g.auroc.std()), "min": float(g.auroc.min()),
                          "max": float(g.auroc.max()), "n": int(len(g))} for m, g in rep.groupby("model")}
print(out["repeated_cv"])

# 10 training seeds, main window
trm, cam, tem = add_eb(adv[adv.appt_date <= "2016-05-24"],
                       [adv[(adv.appt_date > "2016-05-24") & (adv.appt_date <= "2016-05-31")],
                        adv[adv.appt_date > "2016-05-31"]])
seeds = []
for sd in range(10):
    m = lgbm(1000 + sd).fit(trm[FEATS].values, trm["y"].values)
    sc_ = m.predict_proba(cam[FEATS].values)[:, 1]; st = m.predict_proba(tem[FEATS].values)[:, 1]
    pt = platt(sc_, cam["y"].values)(st)
    seeds.append(dict(seed=1000 + sd, auroc=roc_auc_score(tem["y"], pt), ece=ece(tem["y"].values, pt)))
seeds = pd.DataFrame(seeds)
out["training_seeds"] = {k: {"mean": float(seeds[k].mean()), "sd": float(seeds[k].std()),
                             "min": float(seeds[k].min()), "max": float(seeds[k].max())} for k in ["auroc", "ece"]}
print(out["training_seeds"])

# %% [markdown]
# ## Ten independent simulation replications
# Each replication draws new sessions and new random numbers.

# %%
# ---------------- C. simulation iterations ----------------
POL = [("One per slot", "single", {}), ("Flat 20%", "flat", {}),
       ("EV rule, SMOTE", "ev", {"prob": "q_smote"}), ("EV rule, calibrated", "ev", {}),
       ("Poisson-binomial rule", "pb", {"s": 0, "alpha": 0.30})]
reps = []
for r in range(10):
    dd = sc.make_days(te, 5000, 5000 + r)
    res = {nm: sc.summarise(p, sc.simulate(p, dd, pol, **kw)) for nm, pol, kw in POL}
    for nm, sm in res.items():
        reps.append(dict(replication=r, policy=nm, **sc.clean(sm)))
    reps.append(dict(replication=r, policy="PB minus flat (cost)",
                     cost=sc.paired_ci(res["Poisson-binomial rule"]["_cost"], res["Flat 20%"]["_cost"])[0]))
    print("rep", r, round(res["Poisson-binomial rule"]["cost"], 1), round(res["Flat 20%"]["cost"], 1))
reps = pd.DataFrame(reps)
reps.to_csv(f"{OUT}/sim_replications.csv", index=False)
agg = reps.groupby("policy")[["utilisation", "mean_wait", "overtime", "cost", "booked"]].agg(["mean", "std", "min", "max"])
out["sim_replications"] = {pol: {f"{a}_{b}": float(v) for (a, b), v in row.items() if pd.notna(v)}
                           for pol, row in agg.iterrows()}
out["sim_replications_caps_met_share"] = reps.dropna(subset=["meets_caps"]).groupby("policy")["meets_caps"].mean().to_dict()

# %% [markdown]
# ## Tune and test in each time window

# %%
# full procedure per time window: tune (s, alpha) on that window's calibration days, test on its test days
wsim = []
for name, (cw, tw) in win_probs.items():
    tune_days = sc.make_days(cw, 2000, SEED)
    best, _ = sc.tune(p, tune_days)
    tdays = sc.make_days(tw, 5000, SEED + 1)
    r1 = sc.summarise(p, sc.simulate(p, tdays, "single"))
    r2 = sc.summarise(p, sc.simulate(p, tdays, "flat"))
    r5 = sc.summarise(p, sc.simulate(p, tdays, "pb", *best))
    wsim.append(dict(window=name, tuned_s=best[0], tuned_alpha=best[1], test_rate=float(tw["y"].mean()),
                     util_single=r1["utilisation"], util_flat=r2["utilisation"], util_pb=r5["utilisation"],
                     wait_flat=r2["mean_wait"], wait_pb=r5["mean_wait"], ot_flat=r2["overtime"], ot_pb=r5["overtime"],
                     cost_single=r1["cost"], cost_flat=r2["cost"], cost_pb=r5["cost"],
                     caps_flat=r2["meets_caps"], caps_pb=r5["meets_caps"],
                     pb_minus_flat=sc.paired_ci(r5["_cost"], r2["_cost"]),
                     booked_pb=r5["booked"]))
    print(wsim[-1])
out["window_simulation"] = wsim
json.dump(out, open(f"{OUT}/iterations.json", "w"), indent=1, default=float)

# %% [markdown]
# ## Recalibrating window W2
# W2's calibration week includes an outage day, so here it is recalibrated using only days when reminders were being sent.

# %%
outage = pd.to_datetime(["2016-05-09", "2016-05-13", "2016-05-16", "2016-05-17", "2016-05-18", "2016-05-19", "2016-05-20"])
te = pd.read_pickle(f"{OUT}/test_probs.pkl"); p = sc.BASE
res = []
for label, drop in [("W2 as run (outage day in calibration)", False), ("W2 calibrated on normal days only", True)]:
    d = adv["appt_date"]
    tr0 = adv[d <= "2016-05-19"]; ca0 = adv[(d > "2016-05-19") & (d <= "2016-05-25")]; te0 = adv[(d > "2016-05-25") & (d <= "2016-06-03")]
    if drop:
        ca0 = ca0[~ca0.appt_date.isin(outage)]
    tr0, ca0, te0 = add_eb(tr0, [ca0, te0])
    m = lgbm().fit(tr0[FEATS].values, tr0["y"].values)
    s_ca, s_te = m.predict_proba(ca0[FEATS].values)[:, 1], m.predict_proba(te0[FEATS].values)[:, 1]
    p_te = np.clip(platt(s_ca, ca0["y"].values)(s_te), 1e-4, 1 - 1e-4)
    fca = patient_folds(ca0["PatientId"].values, 5, SEED); p_ca = np.zeros(len(ca0))
    for k in range(5):
        mk = fca == k; p_ca[mk] = platt(s_ca[~mk], ca0["y"].values[~mk])(s_ca[mk])
    cw, tw = ca0.assign(p_cal=np.clip(p_ca, 1e-4, 1 - 1e-4)), te0.assign(p_cal=p_te)
    best, _ = sc.tune(p, sc.make_days(cw, 2000, SEED))
    tdays = sc.make_days(tw, 5000, SEED + 1)
    r2 = sc.summarise(p, sc.simulate(p, tdays, "flat")); r5 = sc.summarise(p, sc.simulate(p, tdays, "pb", *best))
    res.append(dict(run=label, calib_days=int(ca0.appt_date.nunique()), calib_rate=float(ca0.y.mean()),
                    test_rate=float(te0.y.mean()), mean_cal=float(p_te.mean()), ece=float(ece(te0.y.values, p_te)),
                    tuned=best, util_pb=r5["utilisation"], wait_pb=r5["mean_wait"], ot_pb=r5["overtime"],
                    cost_pb=r5["cost"], caps_pb=r5["meets_caps"], cost_flat=r2["cost"],
                    pb_minus_flat=sc.paired_ci(r5["_cost"], r2["_cost"])))
    print(res[-1])
json.dump(res, open(f"{OUT}/window_fix.json", "w"), indent=1, default=float)

# %% [markdown]
# ## Cost per replication

# %%
import matplotlib.pyplot as plt
from config import FIG

rp = reps[reps.policy.isin(["Flat 20%", "Poisson-binomial rule"])].pivot(
    index="replication", columns="policy", values="cost")
print(rp.round(1).to_string())
fig, ax = plt.subplots(figsize=(6.5, 3))
ax.plot(rp.index, rp["Flat 20%"], "o-", color="#999999", label="Flat 20%")
ax.plot(rp.index, rp["Poisson-binomial rule"], "o-", color="#1f4e9c", label="Proposed rule")
ax.set_xlabel("Replication (5,000 new sessions each)")
ax.set_ylabel("Cost per session ($)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "nb06_replications.png", dpi=150)
plt.show()
print(pd.DataFrame(out["rolling_windows"])[["window", "n_test", "test_rate", "auroc", "ece_cal", "mean_cal"]].round(4).to_string(index=False))
