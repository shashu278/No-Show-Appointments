# Lets this file find config.py, simcore.py and sms_common.py in the project folder,
# whether it runs as a script or cell by cell in the VS Code Interactive Window.
import sys, pathlib
try:
    _here = pathlib.Path(__file__).resolve().parent
except NameError:  # Interactive Window: no __file__, working folder is this file's folder
    _here = pathlib.Path.cwd()
sys.path.insert(0, str(_here if (_here / "config.py").exists() else _here.parent))

# %% [markdown]
# # 10 · Poster figures
#
# Redraws the main results at poster size (36 × 48 in) from the saved outputs of notebooks 01–08. Fonts are sized for reading at print size, and each figure is saved as a 300 dpi PNG and a vector PDF. The system architecture diagram is a schematic of the pipeline, not a result.
#
# **Input:** `out/clean.pkl`, `out/model_summary.json`, `out/sms_results.json`, `out/natexp_adjusted.json`, `out/sim_sensitivity_full.csv`
# **Output:** `figures/poster_*.png` and `figures/poster_*.pdf`

# %% [markdown]
# ## Style
# One sans-serif font, one blue for the proposed method or main estimate, greys for baselines, and red only for results that break a limit.

# %%
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from config import OUT, FIG

BLUE, DARK, GREY, LIGHT, RED = "#1f4e9c", "#333333", "#8a8a8a", "#c9d6ea", "#c0392b"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 18,
                     "axes.titlesize": 19, "axes.labelsize": 18, "xtick.labelsize": 16, "ytick.labelsize": 16,
                     "legend.fontsize": 15, "axes.linewidth": 1.0, "pdf.fonttype": 42})


def tidy(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300)
    fig.savefig(FIG / f"{name}.pdf")
    plt.show()

# %% [markdown]
# ## System architecture
# Data sources on the left, the prediction and reminder branches in the middle, and the booking rule and clinic simulation on the right.

# %%
fig, ax = plt.subplots(figsize=(10.3, 8.6))
ax.set_xlim(0, 103)
ax.set_ylim(0, 86)
ax.axis("off")


def box(x, y, w, h, text, fc, ec=BLUE, bold=False, fs=15.5, tc=DARK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(x1, y1, x2, y2, label=None, lx=0, ly=0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.8, mutation_scale=20))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=13, color=DARK, ha="center")


SRC, PROC, OUTC = "#eef2f9", "#ffffff", "#e3ecf8"
# row 1: data in
box(1, 70, 30, 13, "Vitória appointments\n110,527 bookings\n62,299 patients", SRC)
box(36, 70, 30, 13, "Cleaning + leak-free\nhistory (earlier\ndates only)", PROC)
box(71, 70, 31, 13, "Lead-time gate\nwalk-ins (lead 0) vs\nadvance bookings", PROC)
# row 2: reminder branch (left, middle) and prediction branch (right)
box(1, 47, 30, 15, "Design B: 7 outage\ndays with no SMS\n(natural experiment)", PROC)
box(36, 47, 30, 15, "Design A: AIPW,\n21 covariates,\ncross-fitted\n(3+ days ahead)", PROC)
box(71, 47, 31, 15, "5 model families,\ngrouped CV selection,\nPlatt calibration\n→ calibrated p", PROC)
# row 3: robustness, per-booking effect, booking rule
box(1, 26, 30, 14, "Robustness: E-value,\ntipping point, placebo,\n20 reruns", PROC)
box(36, 26, 30, 14, "DR-learner\nper-booking effect τ\nreminder targeting", PROC)
box(71, 26, 31, 14, "Poisson-binomial\nbooking rule\nP(A > 16+s) ≤ α", OUTC, bold=True)
# row 4: simulation
box(1, 2, 30, 16, "Hangu clinic\nconsultation times\n6,637 visits", SRC)
box(36, 2, 30, 16, "Clinic simulation\n5,000 sessions,\n2016 attendance\nreplayed", PROC)
box(71, 2, 31, 16, "Utilisation, wait,\novertime, cost\n+ 37 sensitivity\nsettings", OUTC)
arrow(31, 76.5, 36, 76.5)
arrow(66, 76.5, 71, 76.5)
arrow(86.5, 70, 86.5, 62)
ax.plot([76, 76, 51], [70, 66, 66], color=DARK, lw=1.8)
arrow(51, 66.05, 51, 62)
ax.text(63.5, 66.8, "3+ days ahead", fontsize=12.5, color=DARK, ha="center", va="bottom")
ax.annotate("", xy=(31, 54.5), xytext=(36, 54.5),
            arrowprops=dict(arrowstyle="<|-|>", color=DARK, lw=1.8, mutation_scale=20))
arrow(16, 47, 16, 40)
arrow(51, 47, 51, 40)
arrow(86.5, 47, 86.5, 40)
arrow(66, 33, 71, 33)
ax.plot([86.5, 86.5, 51], [26, 22, 22], color=DARK, lw=1.8)
arrow(51, 22.05, 51, 18)
arrow(31, 10, 36, 10)
arrow(66, 10, 71, 10)
fig.tight_layout(pad=0.2)
save(fig, "poster_architecture")

# %% [markdown]
# ## EDA: no-show rate by lead time, and the reminder paradox
# The top panel shows why walk-ins and advance bookings are modelled separately. The bottom panel shows that pooled data make reminders look harmful, because only bookings made 3+ days ahead receive them.

# %%
df = pd.read_pickle(OUT / "clean.pkl")
lead_rate = df.assign(L=df["lead"].clip(upper=30)).groupby("L")["y"].mean() * 100
bands = [(0, 0, "Same day"), (1, 2, "1–2 d"), (3, 6, "3–6 d"), (7, 21, "7–21 d"), (22, 30, "22–30 d"), (31, 999, "31+ d")]
rows = [("All", 100 * df.loc[df.SMS == 0, "y"].mean(), 100 * df.loc[df.SMS == 1, "y"].mean())]
for lo, hi, lab in bands:
    g = df[(df.lead >= lo) & (df.lead <= hi)]
    rows.append((lab, 100 * g.loc[g.SMS == 0, "y"].mean(),
                 100 * g.loc[g.SMS == 1, "y"].mean() if (g.SMS == 1).any() else np.nan))
tab = pd.DataFrame(rows, columns=["group", "No SMS", "SMS"])

fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.3, 8.2), gridspec_kw={"height_ratios": [1, 1.05]})
a1.bar(lead_rate.index, lead_rate.values, color=[RED if L == 0 else BLUE for L in lead_rate.index], width=0.8)
a1.set_xlabel("Lead time in days (30 = 30 or more)")
a1.set_ylabel("No-show rate (%)")
a1.set_title("(a) Walk-ins (red) almost always attend", loc="left")
a1.grid(axis="y", color="#e5e5e5")
tidy(a1)
xx = np.arange(len(tab))
a2.bar(xx - 0.2, tab["No SMS"], 0.4, color=GREY, label="No SMS")
a2.bar(xx + 0.2, tab["SMS"], 0.4, color=BLUE, label="SMS")
a2.set_xticks(xx)
a2.set_xticklabels(tab["group"])
a2.set_ylabel("No-show rate (%)")
a2.set_title("(b) Pooled, SMS looks harmful; within a lead band it helps", loc="left")
a2.legend(frameon=False, loc="upper left")
a2.grid(axis="y", color="#e5e5e5")
tidy(a2)
fig.tight_layout(h_pad=1.5)
save(fig, "poster_eda")
print(tab.round(1).to_string(index=False))

# %% [markdown]
# ## Reliability of the predicted probabilities
# Predicted against observed no-show rate in ten probability bins on the test week. Bins with fewer than 50 bookings are left out.

# %%
ms = json.load(open(OUT / "model_summary.json"))
fig, ax = plt.subplots(figsize=(10.3, 5.6))
for key, lab, col, mk in [("reliability_smote", "XGBoost + SMOTE (uncalibrated)", RED, "s"),
                          ("reliability_raw", "LightGBM, raw", GREY, "^"),
                          ("reliability_cal", "LightGBM + Platt (used)", BLUE, "o")]:
    rb = pd.DataFrame(ms[key])
    rb = rb[rb["n"] >= 50]
    ax.plot(100 * rb["mean_p"], 100 * rb["observed"], marker=mk, color=col, lw=2.2, ms=9, label=lab)
ax.plot([0, 80], [0, 80], ls="--", color=DARK, lw=1.2, label="Perfect calibration")
ax.set_xlim(0, 75)
ax.set_ylim(0, 75)
ax.set_xlabel("Predicted no-show rate (%)")
ax.set_ylabel("Observed no-show rate (%)")
ax.legend(frameon=False, loc="upper left")
ax.grid(color="#e5e5e5")
tidy(ax)
fig.tight_layout()
save(fig, "poster_reliability")

# %% [markdown]
# ## Effect of an SMS reminder across designs
# Design A adjusts for 21 measured covariates; Design B uses seven days when no reminders were sent (per SMS sent). Bars are 95% intervals.

# %%
sms = json.load(open(OUT / "sms_results.json"))
ne = json.load(open(OUT / "natexp_adjusted.json"))
est = sms["estimates"]
rows = [("Same lead-day comparison", *est["Stratified by lead-time day"]),
        ("IPTW", *est["IPTW (stabilised)"]),
        ("AIPW (main)", *est["AIPW (doubly robust)"]),
        ("AIPW, trimmed 0.05–0.95", *sms["trimmed_0.05_0.95"]["aipw_pp"]),
        ("AIPW, incl. outage days", *sms["aipw_full_cohort_pp"])]
for lab, r in zip(["Lead-day matched", "+ weekday", "+ weekday + date trend", "+ trend + covariates"], ne["rows"]):
    rows.append((lab, *r["per_sms"]))
rows.append(("Nearby working days only", *ne["nearby_days"]["per_sms"]))
ys, pos = [], 0
for i in range(len(rows)):
    if i == 5:
        pos += 1.4
    ys.append(-pos)
    pos += 1
fig, ax = plt.subplots(figsize=(10.3, 7.4))
for (lab, e, lo, hi), yy in zip(rows, ys):
    c = BLUE if lab in ("AIPW (main)", "+ trend + covariates") else DARK
    ax.plot([lo, hi], [yy, yy], color=c, lw=3)
    ax.plot(e, yy, "o", color=c, ms=11 if c == BLUE else 8)
    ax.text(0.45, yy, f"{e:.2f}".replace("-", "−"), va="center", fontsize=15, color=c)
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in rows])
ax.axvline(0, color=DARK, lw=1.2)
ax.set_xlim(-7.5, 1.8)
ax.set_xticks(range(-7, 1))
ax.set_xlabel("Change in no-show rate (percentage points)")
ax.set_ylim(ys[-1] - 0.8, ys[0] + 1.5)
ax.grid(axis="x", color="#e5e5e5")
tidy(ax)
fig.tight_layout()
fig.canvas.draw()
inv = fig.transFigure.inverted()
x_left = inv.transform(ax.transAxes.transform((0, 0)))[0]
for y0, t in [(ys[0] + 1.0, "Design A: covariate adjustment"), (ys[5] + 1.0, "Design B: natural experiment (per SMS sent)")]:
    ax.text(-7.4, y0, t, fontsize=16, fontweight="bold", va="center", ha="left", color=DARK)
save(fig, "poster_sms_effect")

# %% [markdown]
# ## Cost per session as the clinic no-show rate changes
# Simulated attendance with every patient's no-show odds scaled to reach each rate. Hollow markers break the wait or overtime limit.

# %%
d = pd.read_csv(OUT / "sim_sensitivity_full.csv")
d = d[d.scenario == "Clinic no-show rate"].copy()
d["rate"] = d["value"].str.rstrip("%").astype(int)
fig, ax = plt.subplots(figsize=(10.3, 5.8))
for pol, lab, ls, col, lw in [("Flat 10%", "Flat 10%", ":", GREY, 2), ("Flat 20%", "Flat 20%", "-", DARK, 2),
                              ("Flat 30%", "Flat 30%", "--", GREY, 2), ("PB retuned", "Proposed rule (re-tuned)", "-", BLUE, 3.2)]:
    g = d[d.policy == pol].sort_values("rate")
    ax.plot(g["rate"], g["cost"], ls=ls, color=col, lw=lw, label=lab)
    for x, yv, ok in zip(g["rate"], g["cost"], g["meets_caps"].astype(bool)):
        ax.plot(x, yv, "o", ms=10, mfc=col if ok else "white", mec=col, mew=2)
rates = sorted(d["rate"].unique())
ax.axvline(26, color=GREY, lw=1, ls="--")
ax.text(26.6, 740, "test week (26%)", fontsize=14, color=GREY)
ax.set_xticks(rates)
ax.set_xticklabels([f"{x}%" for x in rates])
ax.set_ylim(700, 1800)
ax.set_xlabel("Clinic no-show rate (advance bookings)")
ax.set_ylabel("Cost per session ($)")
ax.legend(frameon=False, loc="upper right", ncol=2)
ax.grid(axis="y", color="#e5e5e5")
tidy(ax)
fig.tight_layout()
save(fig, "poster_cost_by_rate")
print(f"Saved to {FIG}")
