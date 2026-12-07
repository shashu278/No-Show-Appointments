# Lets this file find config.py, simcore.py and sms_common.py in the project folder,
# whether it runs as a script or cell by cell in the VS Code Interactive Window.
import sys, pathlib
try:
    _here = pathlib.Path(__file__).resolve().parent
except NameError:  # Interactive Window: no __file__, working folder is this file's folder
    _here = pathlib.Path.cwd()
sys.path.insert(0, str(_here if (_here / "config.py").exists() else _here.parent))

# %% [markdown]
# # 01 · Data preparation
#
# Loads the appointment file, removes impossible rows, builds the features used by every later notebook, and splits the bookings by date.
#
# **Input:** `data/KaggleV2-May-2016.csv`  
# **Output:** `out/clean.pkl`, `out/prep_summary.json`

# %% [markdown]
# ## Imports
# File paths and the random seed are set in `config.py`.

# %%
import numpy as np
import pandas as pd
from config import OUT, ROOT, NOSHOW_CSV as RAW   # file locations are set in config.py

# %% [markdown]
# ## Load the file and compute lead time
# Columns are renamed to fix spelling in the original file. `y = 1` marks a no-show. Lead time is the number of whole days between booking and appointment, because the appointment date has no clock time.

# %%
df = pd.read_csv(RAW)
n_raw = len(df)
df = df.rename(columns={"Hipertension": "Hypertension", "Handcap": "Handicap",
                        "No-show": "NoShow", "SMS_received": "SMS"})
df["y"] = (df["NoShow"] == "Yes").astype(int)
df["sched_ts"] = pd.to_datetime(df["ScheduledDay"]).dt.tz_localize(None)
df["appt_date"] = pd.to_datetime(df["AppointmentDay"]).dt.tz_localize(None).dt.normalize()
df["sched_date"] = df["sched_ts"].dt.normalize()

# Lead time in calendar days (appointment dates carry no clock time)
df["lead"] = (df["appt_date"] - df["sched_date"]).dt.days

# %% [markdown]
# ## Remove impossible rows
# Drops bookings made after their appointment date, and ages below 0 or above 110.

# %%
clean_log = {
    "raw_rows": n_raw,
    "booked_after_appointment": int((df["lead"] < 0).sum()),
    "age_below_0_or_above_110": int(((df["Age"] < 0) | (df["Age"] > 110)).sum()),
}
df = df[(df["lead"] >= 0) & (df["Age"] >= 0) & (df["Age"] <= 110)].copy()
clean_log["clean_rows"] = len(df)
clean_log["clean_patients"] = int(df["PatientId"].nunique())

# %% [markdown]
# ## Features known at booking time
# - Booking hour as a sine/cosine pair, so 23:00 and 00:00 sit next to each other. The values are read from `book_hour_table.csv`, a fixed table of the 1,440 possible booking times, so they are identical on Windows and Linux.
# - Day of the week of the booking and of the appointment, and a Monday/Friday flag.
# - Number of appointments the patient holds on the same date.
# - Handicap split into a flag and a level.

# %%
# ---- booking-time features ----
# Booking time has 1,440 possible values (hour + minute). Their sine and cosine are read from
# book_hour_table.csv, which stores np.sin / np.cos of 2*pi*(hour + minute/60)/24 exactly (hex floats).
# Recomputing them gives last-bit differences between Windows and Linux, and LightGBM is sensitive
# enough to that for downstream results to change; a fixed table makes every machine identical.
hour_table = pd.read_csv(ROOT / "book_hour_table.csv")
minute_of_day = (df["sched_ts"].dt.hour * 60 + df["sched_ts"].dt.minute).to_numpy()
df["book_hour_sin"] = hour_table["sin_hex"].map(float.fromhex).to_numpy()[minute_of_day]
df["book_hour_cos"] = hour_table["cos_hex"].map(float.fromhex).to_numpy()[minute_of_day]
df["book_wday"] = df["sched_ts"].dt.dayofweek
df["appt_wday"] = df["appt_date"].dt.dayofweek
df["mon_or_fri"] = df["appt_wday"].isin([0, 4]).astype(int)
df["log_lead"] = np.log1p(df["lead"])
df["male"] = (df["Gender"] == "M").astype(int)
df["handicap_flag"] = (df["Handicap"] > 0).astype(int)
df["same_day_bookings"] = df.groupby(["PatientId", "appt_date"])["AppointmentID"].transform("count")

# %% [markdown]
# ## Leak-free patient history
# For each appointment, history counts only the patient's visits on **earlier dates**: past visits and no-shows, the last outcome, days since the last visit, and a rolling three-visit no-show rate. Patients with no earlier visit get −1 in the gap, last-outcome and rolling-rate columns.

# %%
# ---- leak-free (as-of) history: only visits dated BEFORE this appointment's date ----
df = df.sort_values(["PatientId", "appt_date", "AppointmentID"]).reset_index(drop=True)
day = (df.groupby(["PatientId", "appt_date"])
         .agg(n_day=("y", "size"), ns_day=("y", "sum")).reset_index())
day = day.sort_values(["PatientId", "appt_date"])
g = day.groupby("PatientId")
day["prev_visits"] = g["n_day"].cumsum() - day["n_day"]
day["prev_noshows"] = g["ns_day"].cumsum() - day["ns_day"]
day["prev_date"] = g["appt_date"].shift(1)
day["days_since_prev"] = (day["appt_date"] - day["prev_date"]).dt.days
# last outcome on the previous visit day (1 if any no-show that day)
day["last_noshow"] = g["ns_day"].shift(1).gt(0).astype(float)
day.loc[day["prev_date"].isna(), "last_noshow"] = np.nan
# rolling rate over the previous 3 visit days
day["rate_day"] = day["ns_day"] / day["n_day"]
day["roll3_rate"] = g["rate_day"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
df = df.merge(day[["PatientId", "appt_date", "prev_visits", "prev_noshows", "days_since_prev",
                   "last_noshow", "roll3_rate"]], on=["PatientId", "appt_date"], how="left")
df["days_since_prev"] = df["days_since_prev"].fillna(-1)
df["last_noshow"] = df["last_noshow"].fillna(-1)
df["roll3_rate"] = df["roll3_rate"].fillna(-1)
df["has_history"] = (df["prev_visits"] > 0).astype(int)

# %% [markdown]
# ## Checking booking-ordered history for leakage
# Many patients book several visits at once. If history were ordered by booking time, a later visit's outcome could count as "past". This cell measures how often that would happen. The booking-ordered columns are kept only for the leakage test in notebook 02.

# %%
# ---- leak audit: booking-ordered history would pull later outcomes in ----
b = df.sort_values(["PatientId", "sched_ts", "AppointmentID"]).copy()
b["bo_prev"] = b.groupby("PatientId").cumcount()
b["bo_prev_ns"] = b.groupby("PatientId")["y"].cumsum() - b["y"]
# for each booking with an earlier booking, does any earlier-booked visit happen on/after this date?
b["max_prior_appt"] = b.groupby("PatientId")["appt_date"].transform(lambda s: s.shift(1).cummax())
has_prior = b["bo_prev"] > 0
leak_share = float((b.loc[has_prior, "max_prior_appt"] >= b.loc[has_prior, "appt_date"]).mean())
df = df.merge(b[["AppointmentID", "bo_prev", "bo_prev_ns"]], on="AppointmentID")
clean_log["booking_order_leak_share"] = round(leak_share, 4)

# %% [markdown]
# ## Walk-ins vs advance bookings, and date splits
# Same-day bookings (lead time 0) are walk-ins and are modelled separately. Advance bookings are split by appointment date into training (29 Apr–24 May), calibration (25–31 May) and test (1–8 Jun) weeks, so models are always tested on later days than they learned from.

# %%
# ---- gate and date splits ----
df["track"] = np.where(df["lead"] == 0, "walkin", "advance")
d = df["appt_date"]
df["split"] = np.select(
    [d <= "2016-05-24", d <= "2016-05-31"], ["train", "calib"], default="test")

summary = {
    **clean_log,
    "walkin_n": int((df.track == "walkin").sum()),
    "walkin_rate": round(df.loc[df.track == "walkin", "y"].mean(), 4),
    "advance_n": int((df.track == "advance").sum()),
    "advance_rate": round(df.loc[df.track == "advance", "y"].mean(), 4),
}
adv = df[df.track == "advance"]
for s in ["train", "calib", "test"]:
    summary[f"adv_{s}_n"] = int((adv.split == s).sum())
    summary[f"adv_{s}_rate"] = round(adv.loc[adv.split == s, "y"].mean(), 4)
    summary[f"adv_{s}_days"] = int(adv.loc[adv.split == s, "appt_date"].nunique())
summary["adv_train_no_history_share"] = round(1 - adv.loc[adv.split == "train", "has_history"].mean(), 4)

df.to_pickle(f"{OUT}/clean.pkl")
pd.Series(summary).to_json(f"{OUT}/prep_summary.json", indent=1)
for k, v in summary.items():
    print(f"{k:32s} {v}")

# %% [markdown]
# ## No-show rate by lead time

# %%
import matplotlib.pyplot as plt
from config import FIG

lead_rate = df.assign(L=df["lead"].clip(upper=30)).groupby("L")["y"].mean() * 100
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.bar(lead_rate.index, lead_rate.values,
       color=["#c0504d" if L == 0 else "#1f4e9c" for L in lead_rate.index])
ax.set_xlabel("Lead time in days (30 = 30 or more)")
ax.set_ylabel("No-show rate (%)")
ax.set_title("No-show rate by lead time: walk-ins (red) vs advance bookings (blue)")
fig.tight_layout()
fig.savefig(FIG / "nb01_noshow_by_lead.png", dpi=150)
plt.show()
print(lead_rate.round(1).head(8).to_string())

# %% [markdown]
# Walk-ins almost always attend, while advance bookings miss far more often. That gap is why the two groups get separate models.

# %% [markdown]
# ## SMS reminders: pooled vs within lead-time bands

# %%
viz_bands = [(0, 0, "Same day"), (1, 2, "1-2 d"), (3, 6, "3-6 d"), (7, 21, "7-21 d"),
             (22, 30, "22-30 d"), (31, 999, "31+ d")]
viz_rows = [("All bookings", 100 * df.loc[df.SMS == 0, "y"].mean(), 100 * df.loc[df.SMS == 1, "y"].mean())]
for lo, hi, lab in viz_bands:
    g = df[(df.lead >= lo) & (df.lead <= hi)]
    viz_rows.append((lab, 100 * g.loc[g.SMS == 0, "y"].mean(),
                     100 * g.loc[g.SMS == 1, "y"].mean() if (g.SMS == 1).any() else np.nan))
viz_tab = pd.DataFrame(viz_rows, columns=["group", "No SMS", "SMS"]).set_index("group")
print(viz_tab.round(1).to_string())
ax = viz_tab.plot.bar(figsize=(8, 3.2), color=["#999999", "#1f4e9c"], rot=0)
ax.set_ylabel("No-show rate (%)")
ax.set_title("Pooled, SMS looks harmful; within the same lead time it helps")
plt.tight_layout()
plt.savefig(FIG / "nb01_sms_paradox.png", dpi=150)
plt.show()

# %% [markdown]
# Pooled, reminded patients look worse. Only bookings made 3+ days ahead receive reminders, and those are the riskiest bookings. Within each lead-time band the reminded group misses less. Notebook 03 estimates the effect properly.
