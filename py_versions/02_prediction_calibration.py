# Lets this file find config.py, simcore.py and sms_common.py in the project folder,
# whether it runs as a script or cell by cell in the VS Code Interactive Window.
import sys, pathlib
try:
    _here = pathlib.Path(__file__).resolve().parent
except NameError:  # Interactive Window: no __file__, working folder is this file's folder
    _here = pathlib.Path.cwd()
sys.path.insert(0, str(_here if (_here / "config.py").exists() else _here.parent))

# %% [markdown]
# # 02 · Prediction and calibration
#
# Trains five model families on advance bookings, calibrates their probabilities, and saves the calibrated probabilities used by the overbooking simulator.
#
# **Input:** `out/clean.pkl`  
# **Output:** `out/test_probs.pkl`, `out/calib_probs.pkl`, `out/model_summary.json`, `out/test_metrics_all.csv`

# %% [markdown]
# ## Imports and data
# `M_PRIOR` is the shrinkage weight for the history rate below. `rng` is used by the bootstrap.

# %%
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
from config import OUT
SEED = 668
rng = np.random.default_rng(SEED)
M_PRIOR = 3

df = pd.read_pickle(f"{OUT}/clean.pkl")
adv = df[df.track == "advance"].copy()


# %% [markdown]
# ## Empirical Bayes history rate
# Most patients have zero or one earlier visit, so a raw no-show rate is 0 or 1. Each rate is pulled toward the neighbourhood rate: (earlier no-shows + 3 × neighbourhood rate) / (earlier visits + 3). In the training window the neighbourhood rate comes from the other folds, so a patient's own outcomes never feed their own feature.

# %%
# ---------------- Empirical Bayes shrinkage of patient history (Eq. 1) ----------------
def neigh_rate(train_part):
    return train_part.groupby("Neighbourhood")["y"].mean()


def eb_rate(frame, p_n, global_rate):
    pn = frame["Neighbourhood"].map(p_n).fillna(global_rate)
    return (frame["prev_noshows"] + M_PRIOR * pn) / (frame["prev_visits"] + M_PRIOR), pn


tr = adv[adv.split == "train"].copy()
gkf = GroupKFold(n_splits=5)
folds = list(gkf.split(tr, groups=tr["PatientId"]))
tr["eb_rate"] = np.nan
tr["neigh_rate"] = np.nan
g_rate = tr["y"].mean()
for fit_idx, oof_idx in folds:  # out-of-fold neighbourhood rate
    pn = neigh_rate(tr.iloc[fit_idx])
    r, p = eb_rate(tr.iloc[oof_idx], pn, g_rate)
    tr.iloc[oof_idx, tr.columns.get_loc("eb_rate")] = r.values
    tr.iloc[oof_idx, tr.columns.get_loc("neigh_rate")] = p.values
pn_full = neigh_rate(tr)
rest = adv[adv.split != "train"].copy()
rest["eb_rate"], rest["neigh_rate"] = eb_rate(rest, pn_full, g_rate)
adv = pd.concat([tr, rest])

# %% [markdown]
# ## Features, splits and helper functions
# Defines the feature list, the five model families (L2 logistic regression, random forest, XGBoost, LightGBM, CatBoost) and the metrics. `ece()` is the expected calibration error over ten equal-width probability bins.

# %%
FEATS = ["lead", "log_lead", "book_hour_sin", "book_hour_cos", "book_wday", "appt_wday", "mon_or_fri",
         "same_day_bookings", "Age", "male", "Scholarship", "Hypertension", "Diabetes", "Alcoholism",
         "handicap_flag", "Handicap", "SMS", "prev_visits", "prev_noshows", "days_since_prev",
         "last_noshow", "roll3_rate", "has_history", "eb_rate", "neigh_rate"]

tr = adv[adv.split == "train"]
ca = adv[adv.split == "calib"]
te = adv[adv.split == "test"]
Xtr, ytr, gtr = tr[FEATS].values, tr["y"].values, tr["PatientId"].values
Xca, yca = ca[FEATS].values, ca["y"].values
Xte, yte = te[FEATS].values, te["y"].values


def make_models():
    return {
        "Logistic regression (L2)": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
        "Random forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=40, max_features=0.4,
                                                n_jobs=-1, random_state=SEED),
        "XGBoost": xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=5, subsample=0.8,
                                     colsample_bytree=0.8, min_child_weight=20, eval_metric="logloss",
                                     n_jobs=-1, random_state=SEED),
        "LightGBM": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                                       min_child_samples=50, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, random_state=SEED, verbose=-1, force_row_wise=True, deterministic=True),
        "CatBoost": CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, random_seed=SEED,
                                       verbose=0),
    }


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.sum() / len(y) * abs(y[m].mean() - p[m].mean())
    return tot


def metrics(y, p):
    return {"AUROC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p), "ECE": ece(y, p), "mean_p": float(np.mean(p)),
            "observed": float(np.mean(y))}


# %% [markdown]
# ## Model selection by grouped cross-validation
# Five folds grouped by patient, so a patient never appears in both the fitting and the scoring part. The family with the lowest log loss is selected, because log loss rewards honest probabilities. All families are then refit on the full training window, and an XGBoost model trained on SMOTE-balanced data is added for comparison.

# %%
# ---------------- 1. model selection by 5-fold patient-grouped CV on training ----------------
cv_rows = []
for name in make_models():
    oof = np.zeros(len(ytr))
    for fit_idx, oof_idx in folds:
        m = make_models()[name]
        m.fit(Xtr[fit_idx], ytr[fit_idx])
        oof[oof_idx] = m.predict_proba(Xtr[oof_idx])[:, 1]
    cv_rows.append({"model": name, "cv_AUROC": roc_auc_score(ytr, oof),
                    "cv_PR_AUC": average_precision_score(ytr, oof), "cv_logloss": log_loss(ytr, oof)})
    print("CV", name, round(cv_rows[-1]["cv_AUROC"], 4), round(cv_rows[-1]["cv_PR_AUC"], 4))
cv = pd.DataFrame(cv_rows).sort_values("cv_logloss")
best_name = cv.iloc[0]["model"]
print("Selected by CV log loss:", best_name)

# fit every family on the full training window; raw (uncalibrated) test metrics
fitted, raw_scores = {}, {}
for name, m in make_models().items():
    m.fit(Xtr, ytr)
    fitted[name] = m
    raw_scores[name] = (m.predict_proba(Xca)[:, 1], m.predict_proba(Xte)[:, 1])

# SMOTE contrast: XGBoost trained on SMOTE-balanced data, kept uncalibrated
Xs, ys = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
smote = make_models()["XGBoost"].fit(Xs, ys)
smote_ca, smote_te = smote.predict_proba(Xca)[:, 1], smote.predict_proba(Xte)[:, 1]


# %% [markdown]
# ## Calibration
# Three calibrators are fitted on the calibration week and compared by grouped cross-validation:
# - **Platt scaling:** a logistic curve on the logit of the score.
# - **Isotonic regression:** a non-decreasing step function.
# - **Venn-Abers:** isotonic regression fitted twice per score, which also gives an interval.

# %%
# ---------------- 2. calibrators fitted on the calibration week ----------------
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_platt(s, y):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(s).reshape(-1, 1), y)
    return lambda q: lr.predict_proba(logit(q).reshape(-1, 1))[:, 1]


def fit_isotonic(s, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
    return iso.predict


def fit_venn_abers(s, y):
    """Inductive Venn-Abers: for each new score, refit isotonic with the point labelled 0 and 1.
    Scores are rounded to 3 decimals so we refit once per unique value."""
    s_r = np.round(s, 3)

    def predict(q, return_interval=False):
        q_r = np.round(q, 3)
        uniq = np.unique(q_r)
        p0s, p1s = {}, {}
        for u in uniq:
            for lab, store in ((0, p0s), (1, p1s)):
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
                iso.fit(np.append(s_r, u), np.append(y, lab))
                store[u] = float(iso.predict([u])[0])
        p0 = np.array([p0s[v] for v in q_r])
        p1 = np.array([p1s[v] for v in q_r])
        merged = p1 / (1 - p0 + p1)
        return (merged, p0, p1) if return_interval else merged
    return predict


CALIB = {"Platt": fit_platt, "Isotonic": fit_isotonic, "Venn-Abers": fit_venn_abers}

# choose the calibrator by 5-fold patient-grouped CV inside the calibration week (log loss)
ca_groups = ca["PatientId"].values
s_ca_best, s_te_best = raw_scores[best_name]
cal_cv = {}
for cname, fn in CALIB.items():
    oof = np.zeros(len(yca))
    for fi, oi in GroupKFold(5).split(Xca, groups=ca_groups):
        oof[oi] = fn(s_ca_best[fi], yca[fi])(s_ca_best[oi])
    cal_cv[cname] = {"logloss": log_loss(yca, np.clip(oof, 1e-6, 1 - 1e-6)), "ECE": ece(yca, oof)}
best_cal = min(cal_cv, key=lambda k: cal_cv[k]["logloss"])
print("Calibrator chosen inside calibration week:", best_cal, cal_cv)

# %% [markdown]
# ## Test-week results
# Scores every family with every calibrator on the test week. The calibration-week probabilities saved for the simulator are out-of-fold, because the booking rule is tuned on those same days.

# %%
# ---------------- 3. test-week results, every family x every calibrator ----------------
rows = []
for name, (s_ca, s_te) in raw_scores.items():
    rows.append({"model": name, "calibration": "none", **metrics(yte, s_te)})
    for cname, fn in CALIB.items():
        rows.append({"model": name, "calibration": cname, **metrics(yte, fn(s_ca, yca)(s_te))})
rows.append({"model": "XGBoost + SMOTE", "calibration": "none", **metrics(yte, smote_te)})
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/test_metrics_all.csv", index=False)

# final probabilities for the simulation
cal_fn = CALIB[best_cal](s_ca_best, yca)
p_ca_cal = np.clip(cal_fn(s_ca_best), 1e-4, 1 - 1e-4)
p_te_cal = np.clip(cal_fn(s_te_best), 1e-4, 1 - 1e-4)
va = CALIB["Venn-Abers"](s_ca_best, yca)
_, va_lo, va_hi = va(s_te_best, return_interval=True)

# CV-free calibration-week probs (for tuning the overbooking rule) use out-of-fold calibration
p_ca_oof = np.zeros(len(yca))
for fi, oi in GroupKFold(5).split(Xca, groups=ca_groups):
    p_ca_oof[oi] = CALIB[best_cal](s_ca_best[fi], yca[fi])(s_ca_best[oi])
p_ca_oof = np.clip(p_ca_oof, 1e-4, 1 - 1e-4)


# %% [markdown]
# ## Bootstrap confidence intervals
# Resamples patients (not rows) 500 times, because visits from the same patient are correlated.

# %%
# ---------------- 4. patient-level bootstrap CIs for the selected model ----------------
def boot(y, p, pid, B=500):
    uniq = np.unique(pid)
    pos = pd.Series(np.arange(len(pid))).groupby(pid).apply(np.array).to_dict()
    out = {k: [] for k in ["AUROC", "PR_AUC", "Brier", "ECE"]}
    for _ in range(B):
        idx = np.concatenate([pos[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        mm = metrics(y[idx], p[idx])
        for k in out:
            out[k].append(mm[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


pid_te = te["PatientId"].values
ci_cal = boot(yte, p_te_cal, pid_te)
ci_raw = boot(yte, s_te_best, pid_te)

# reliability table (10 bins) for figure
def reliability(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [{"bin": b, "n": int((idx == b).sum()), "mean_p": float(p[idx == b].mean()),
             "observed": float(y[idx == b].mean())} for b in range(bins) if (idx == b).sum() > 0]


# %% [markdown]
# ## Leakage test
# Trains the same LightGBM on three versions of history: leak-free, booking-ordered, and a per-patient rate that includes the current visit. The difference shows how much a leaked feature inflates performance.

# %%
# ---------------- 5. leakage audit: same model, three versions of history ----------------
def leak_auc(hist_cols_fn):
    a = adv.copy()
    hist_cols_fn(a)
    t, s = a[a.split == "train"], a[a.split == "test"]
    m = make_models()["LightGBM"].fit(t[FEATS].values, t["y"].values)
    return roc_auc_score(s["y"].values, m.predict_proba(s[FEATS].values)[:, 1])


def as_booking_order(a):
    a["prev_visits"], a["prev_noshows"] = a["bo_prev"], a["bo_prev_ns"]
    a["eb_rate"] = (a["prev_noshows"] + M_PRIOR * a["neigh_rate"]) / (a["prev_visits"] + M_PRIOR)


def as_naive(a):  # per-patient rate over ALL their rows, current visit included
    a["eb_rate"] = a.groupby("PatientId")["y"].transform("mean")
    a["prev_noshows"] = a.groupby("PatientId")["y"].transform("sum")
    a["prev_visits"] = a.groupby("PatientId")["y"].transform("count")


leak = {"as_of (ours)": leak_auc(lambda a: None), "booking_ordered": leak_auc(as_booking_order),
        "naive_including_current": leak_auc(as_naive)}
print("Leak audit AUROC:", leak)

# %% [markdown]
# ## Walk-in model
# A separate LightGBM for same-day bookings, with isotonic calibration.

# %%
# ---------------- 6. walk-in model (Track A), for completeness ----------------
wk = df[df.track == "walkin"].copy()
wk["eb_rate"], wk["neigh_rate"] = eb_rate(wk, neigh_rate(wk[wk.split == "train"]),
                                          wk.loc[wk.split == "train", "y"].mean())
wtr, wca, wte = (wk[wk.split == s] for s in ["train", "calib", "test"])
wm = make_models()["LightGBM"].fit(wtr[FEATS].values, wtr["y"].values)
w_iso = fit_isotonic(wm.predict_proba(wca[FEATS].values)[:, 1], wca["y"].values)
walkin = metrics(wte["y"].values, w_iso(wm.predict_proba(wte[FEATS].values)[:, 1]))

# %% [markdown]
# ## Save outputs

# %%
# ---------------- save ----------------
te_out = te[["AppointmentID", "PatientId", "appt_date", "y", "lead", "Neighbourhood"]].copy()
te_out["p_raw"] = s_te_best
te_out["p_cal"] = p_te_cal
te_out["p_smote"] = smote_te
te_out["va_lo"], te_out["va_hi"] = va_lo, va_hi
te_out.to_pickle(f"{OUT}/test_probs.pkl")
ca_out = ca[["AppointmentID", "PatientId", "appt_date", "y"]].copy()
ca_out["p_cal"] = p_ca_oof
ca_out["p_smote"] = smote_ca
ca_out.to_pickle(f"{OUT}/calib_probs.pkl")

# feature importance (gain) for tree models if available
imp = None
mdl = fitted[best_name]
if hasattr(mdl, "feature_importances_"):
    imp = (pd.Series(mdl.feature_importances_, index=FEATS) / mdl.feature_importances_.sum()) \
        .sort_values(ascending=False).round(4).to_dict()

summary = {
    "features": FEATS, "cv": cv.round(4).to_dict("records"), "selected_model": best_name,
    "calibrator_cv": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in cal_cv.items()},
    "selected_calibrator": best_cal,
    "test_selected_raw": {k: round(v, 4) for k, v in metrics(yte, s_te_best).items()},
    "test_selected_cal": {k: round(v, 4) for k, v in metrics(yte, p_te_cal).items()},
    "test_smote": {k: round(v, 4) for k, v in metrics(yte, smote_te).items()},
    "ci_cal": {k: [round(a, 4), round(b, 4)] for k, (a, b) in ci_cal.items()},
    "ci_raw": {k: [round(a, 4), round(b, 4)] for k, (a, b) in ci_raw.items()},
    "reliability_cal": reliability(yte, p_te_cal), "reliability_raw": reliability(yte, s_te_best),
    "reliability_smote": reliability(yte, smote_te),
    "venn_abers_mean_width": round(float(np.mean(va_hi - va_lo)), 4),
    "leak_audit_auroc": {k: round(v, 4) for k, v in leak.items()},
    "walkin_test": {k: round(v, 4) for k, v in walkin.items()},
    "importance": imp,
    "test_n": int(len(yte)),
}
json.dump(summary, open(f"{OUT}/model_summary.json", "w"), indent=1, default=str)
print(json.dumps({k: summary[k] for k in ["selected_model", "selected_calibrator", "test_selected_raw",
                                           "test_selected_cal", "test_smote", "ci_cal",
                                           "venn_abers_mean_width", "leak_audit_auroc", "walkin_test"]},
                 indent=1))
print(res.round(4).to_string())

# %% [markdown]
# ## Results table

# %%
import matplotlib.pyplot as plt
from config import FIG

table1 = res[(res.model == "LightGBM") | (res.model == "XGBoost + SMOTE")].copy()
table1["mean_p_%"] = (100 * table1["mean_p"]).round(1)
print(table1[["model", "calibration", "AUROC", "PR_AUC", "Brier", "ECE", "mean_p_%"]].round(4).to_string(index=False))
print("\nObserved test-week no-show rate:", round(100 * yte.mean(), 1), "%")
print("Platt AUROC 95% CI:", summary["ci_cal"]["AUROC"], "   Platt ECE 95% CI:", summary["ci_cal"]["ECE"])

# %% [markdown]
# ## Reliability diagram
# Each point is one probability bin: predicted no-show rate against observed rate. Points on the diagonal mean the probabilities can be taken at face value. Bins with fewer than 50 bookings are left out.

# %%
fig, ax = plt.subplots(figsize=(4.8, 4.5))
for key, lab, col in [("reliability_raw", "LightGBM raw", "#999999"),
                      ("reliability_smote", "XGBoost + SMOTE", "#c0504d"),
                      ("reliability_cal", "LightGBM + Platt (used)", "#1f4e9c")]:
    rb = pd.DataFrame(summary[key])
    rb = rb[rb["n"] >= 50]          # skip near-empty bins (a few patients give a meaningless rate)
    ax.plot(rb["mean_p"], rb["observed"], "o-", color=col, label=lab, ms=4)
ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect calibration")
ax.set_xlim(0, 0.8)
ax.set_ylim(0, 0.8)
ax.set_xlabel("Mean predicted no-show probability (bin)")
ax.set_ylabel("Observed no-show rate (bin)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "nb02_reliability.png", dpi=150)
plt.show()

# %% [markdown]
# ## Feature importance
# Share of total gain per feature in the selected model. Gain is a fairer measure than split counts, which favour continuous features such as booking hour.

# %%
gain = fitted[best_name].booster_.feature_importance(importance_type="gain")
imp_s = (pd.Series(gain, index=FEATS) / gain.sum()).sort_values(ascending=False).head(12)[::-1]
print(imp_s[::-1].round(3).to_string())
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(imp_s.index, imp_s.values, color="#1f4e9c")
ax.set_xlabel("Share of total gain")
ax.set_title("Top 12 features, LightGBM")
fig.tight_layout()
fig.savefig(FIG / "nb02_importance.png", dpi=150)
plt.show()
