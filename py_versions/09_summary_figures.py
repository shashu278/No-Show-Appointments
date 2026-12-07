# Lets this file find config.py, simcore.py and sms_common.py in the project folder,
# whether it runs as a script or cell by cell in the VS Code Interactive Window.
import sys, pathlib
try:
    _here = pathlib.Path(__file__).resolve().parent
except NameError:  # Interactive Window: no __file__, working folder is this file's folder
    _here = pathlib.Path.cwd()
sys.path.insert(0, str(_here if (_here / "config.py").exists() else _here.parent))

# %% [markdown]
# # 09 · Summary figures
#
# Draws the two summary figures from the saved outputs.
#
# **Input:** outputs of notebooks 03, 04 and 07  
# **Output:** `figures/fig_sms.pdf/.png`, `figures/fig_rate.pdf/.png`

# %%
import json
import matplotlib.pyplot as plt
import pandas as pd
from config import OUT, FIG
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "axes.unicode_minus": True})

# %% [markdown]
# ## SMS effect across designs
# Design A estimates from notebook 03, and natural-experiment estimates (per SMS sent) from notebook 04, with 95% intervals.

# %%
# ---------------- SMS effect across designs ----------------
sms = json.load(open(f"{OUT}/sms_results.json"))
ne = json.load(open(f"{OUT}/natexp_adjusted.json"))
est = sms["estimates"]
rows = [("Same lead-day comparison", *est["Stratified by lead-time day"]),
        ("IPTW", *est["IPTW (stabilised)"]),
        ("AIPW (main)", *est["AIPW (doubly robust)"]),
        ("AIPW, trimmed 0.05-0.95", *sms["trimmed_0.05_0.95"]["aipw_pp"]),
        ("AIPW, incl. outage days", *sms["aipw_full_cohort_pp"])]
labels_b = ["Lead-day matched", "+ weekday", "+ weekday + date trend", "+ trend + patient covariates"]
for lab, r in zip(labels_b, ne["rows"]):
    rows.append((lab, *r["per_sms"]))
rows.append(("Nearby working days only", *ne["nearby_days"]["per_sms"]))

ys, pos = [], 0
for i in range(len(rows)):
    if i == 5:
        pos += 1.3
    ys.append(-pos)
    pos += 1
fig, ax = plt.subplots(figsize=(3.45, 2.75))
for (lab, e, lo, hi), yy in zip(rows, ys):
    c = "#1f4e9c" if lab == "AIPW (main)" else "#555555"
    ax.plot([lo, hi], [yy, yy], color=c, lw=1.2)
    ax.plot(e, yy, "o", color=c, ms=4.5 if c == "#1f4e9c" else 3.5)
    ax.text(0.35, yy, f"{e:.2f}".replace("-", "−"), va="center", fontsize=6.5)
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in rows])
ax.axvline(0, color="k", lw=0.6)
ax.set_xlim(-7.5, 1.3)
ax.set_xticks(range(-7, 1))
ax.set_xlabel("SMS effect on no-show rate (pp)")
ax.set_ylim(ys[-1] - 0.7, ys[0] + 1.3)
ax.grid(axis="x", lw=0.3, color="#dddddd")
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.canvas.draw()
inv = fig.transFigure.inverted()
x_left = inv.transform(ax.transAxes.transform((0, 0)))[0]
for y0, t in [(ys[0] + 0.9, "Design A (adjustment)"), (ys[5] + 0.9, "Design B (per SMS sent)")]:
    _, fy = inv.transform(ax.transData.transform((0, y0)))
    fig.text(x_left - 0.015, fy, t, fontsize=6.8, fontweight="bold", va="center", ha="right")
fig.savefig(f"{FIG}/fig_sms.pdf")
fig.savefig(f"{FIG}/fig_sms.png", dpi=200)
plt.show()
print("SMS effect figure data:")
for lab, e, lo, hi in rows:
    print(f"  {lab:30s} {e:6.2f}  ({lo:.2f} to {hi:.2f})")

# %% [markdown]
# ## Cost per session by clinic no-show rate
# Simulated attendance. Hollow markers break the wait or overtime limit.

# %%
# ---------------- Cost by clinic no-show rate ----------------
d = pd.read_csv(f"{OUT}/sim_sensitivity_full.csv")
d = d[d.scenario == "Clinic no-show rate"].copy()
d["rate"] = d["value"].str.rstrip("%").astype(int)
series = [("Flat 10%", "Flat 10%", ":"), ("Flat 20%", "Flat 20%", "-"), ("Flat 30%", "Flat 30%", "--"),
          ("PB retuned", "Proposed (re-tuned)", "-")]
fig, ax = plt.subplots(figsize=(3.45, 2.2))
print("Cost by no-show rate figure data (cost per session; * = breaks a limit):")
for pol, lab, ls in series:
    g = d[d.policy == pol].sort_values("rate")
    v, ok, r = g["cost"].round().values, g["meets_caps"].astype(bool).values, g["rate"].values
    c = "#1f4e9c" if pol == "PB retuned" else ("#444444" if pol == "Flat 20%" else "#888888")
    ax.plot(r, v, ls=ls, color=c, lw=1.4 if pol == "PB retuned" else 1.0, label=lab)
    for x, yv, o in zip(r, v, ok):
        ax.plot(x, yv, "o", ms=3.5, mfc=c if o else "white", mec=c, mew=0.9)
    print(f"  {lab:22s} " + "  ".join(f"{x}%: ${yv:,.0f}{'' if o else '*'}" for x, yv, o in zip(r, v, ok)))
rates = sorted(d["rate"].unique())
ax.axvline(26, color="#999999", lw=0.6, ls="--")
ax.text(26.6, 730, "test week", fontsize=6, color="#666666")
ax.set_xticks(rates)
ax.set_xticklabels([f"{x}%" for x in rates])
ax.set_ylim(700, 1800)
ax.set_xlabel("Clinic no-show rate (advance bookings)")
ax.set_ylabel(r"Cost per session (\$)")
ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.02))
ax.grid(axis="y", lw=0.3, color="#dddddd")
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(f"{FIG}/fig_rate.pdf")
fig.savefig(f"{FIG}/fig_rate.png", dpi=200)
plt.show()
print(f"Saved to {FIG}")
