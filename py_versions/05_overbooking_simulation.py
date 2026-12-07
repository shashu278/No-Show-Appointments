# Lets this file find config.py, simcore.py and sms_common.py in the project folder,
# whether it runs as a script or cell by cell in the VS Code Interactive Window.
import sys, pathlib
try:
    _here = pathlib.Path(__file__).resolve().parent
except NameError:  # Interactive Window: no __file__, working folder is this file's folder
    _here = pathlib.Path.cwd()
sys.path.insert(0, str(_here if (_here / "config.py").exists() else _here.parent))

# %% [markdown]
# # 05 · Overbooking rule and clinic simulation
#
# Compares booking policies in a simulated clinic. Each session replays 32 real test-week requests with their actual attendance, while the policies only see predicted probabilities.
#
# **Input:** `out/test_probs.pkl`, `out/calib_probs.pkl`, `data/Data.csv`  
# **Output:** `out/sim_results.json`, `out/sim_main.csv`, `out/tuning_grid.csv`, `out/sim_cost_sweep.csv`, `out/sim_sensitivity.csv`, `out/extra.json`

# %% [markdown]
# ## Settings
# - One physician, 16 slots of 20 minutes, and 32 booking requests per session.
# - Costs: $196 per idle slot, $1.50 per waiting minute and $14.70 per overtime minute.
# - Limits: average wait of at most 10 minutes and average overtime of at most 15.
# - Patients arrive about 10 minutes early on average (normal, SD 6).

# %%
import json
import numpy as np
import pandas as pd

from config import OUT, HANGU_CSV as HANGU
SEED = 668

SLOTS, SLOT_LEN = 16, 20
SESSION = SLOTS * SLOT_LEN
QUEUE = 32                       # patients requesting this session, in random order
N_TUNE, N_EVAL = 2000, 5000
C_WAIT, C_OVER = 1.50, 14.70     # $/min (assumed)
C_IDLE_SLOT = 196.0              # $/idle slot (Kheirkhah et al. 2016)
BASE_RATIO = C_IDLE_SLOT / SLOT_LEN / C_WAIT   # idle $/min over wait $/min = 6.53
CAP_WAIT, CAP_OVER = 10.0, 15.0
ARR_MU, ARR_SD = -10.0, 6.0      # arrival offset vs slot time (min)
TARGET_MEAN = 17.4               # rescaled mean consultation time (min)

# %% [markdown]
# ## Consultation times
# Real consultation times from the Hangu clinic, rescaled to a 17.4-minute mean so a 20-minute slot is realistically tight.

# %%
# ---------------- service times (Hangu) ----------------
h = pd.read_csv(HANGU)
hangu_raw = h["ServTime"].values / 60.0
SCALE = TARGET_MEAN / hangu_raw.mean()
hangu_scaled = hangu_raw * SCALE
ln_sigma = np.sqrt(np.log(1 + (hangu_scaled.std() / hangu_scaled.mean()) ** 2))
ln_mu = np.log(hangu_scaled.mean()) - ln_sigma ** 2 / 2


def draw_service(rng, n, mode):
    if mode == "hangu_scaled":
        return rng.choice(hangu_scaled, n)
    if mode == "hangu_raw":
        return rng.choice(hangu_raw, n)
    if mode == "lognormal":
        return rng.lognormal(ln_mu, ln_sigma, n)
    raise ValueError(mode)


# %% [markdown]
# ## Poisson-binomial arrival distribution
# Each booked patient attends with their own probability. `pb_add` adds one patient to the distribution of the number of arrivals, which gives the exact distribution without approximation.

# %%
# ---------------- Poisson-binomial distribution (Eq. 4) ----------------
def pb_add(dist, q):
    """Add one patient with attendance probability q to an arrival distribution."""
    new = np.zeros(len(dist) + 1)
    new[:-1] += dist * (1 - q)
    new[1:] += dist * q
    return new


def pb_dist(qs):
    d = np.array([1.0])
    for q in qs:
        d = pb_add(d, q)
    return d


# %% [markdown]
# ## Booking policies
# - `pol_single`: one patient per slot.
# - `pol_flat20`: 20 bookings, with the 4 extras double-booked on slots 0, 4, 8 and 12.
# - `ev_rule`: book until expected arrivals reach 16; extras go into random slots.
# - `proposed`: fill 16 slots, then keep adding requests while P(arrivals > 16 + s) ≤ α, up to 12 extra. The least likely attenders share double-booked slots early in the session.

# %%
# ---------------- scheduling policies ----------------
# each returns a list of (queue_index, slot_index)
def pol_single(day):
    return [(i, i) for i in range(SLOTS)]


def pol_flat20(day):
    sched = [(i, i) for i in range(SLOTS)]
    extra_slots = [0, 4, 8, 12]                      # 20% overbook on every fourth slot
    return sched + [(SLOTS + k, s) for k, s in enumerate(extra_slots)]


def ev_rule(q, rng):
    """Book until expected arrivals reach 16; extra patients double-booked in random slots."""
    n, total = 0, 0.0
    while n < len(q) and (total < SLOTS or n < SLOTS):
        total += q[n]
        n += 1
    sched = [(i, i) for i in range(SLOTS)]
    extra = n - SLOTS
    slots = rng.choice(SLOTS, size=min(extra, SLOTS), replace=False) if extra > 0 else []
    return sched + [(SLOTS + k, int(s)) for k, s in enumerate(slots)]


def proposed(q, s, alpha, cap_extra=12):
    """Keep adding patients while P(A > 16 + s) <= alpha. Lowest-attendance patients are paired
    into double-booked slots spread over the first three quarters of the session."""
    dist = pb_dist(q[:SLOTS])
    n = SLOTS
    while n < len(q) and n - SLOTS < cap_extra:
        cand = pb_add(dist, q[n])
        if cand[SLOTS + s + 1:].sum() > alpha:
            break
        dist, n = cand, n + 1
    booked = np.arange(n)
    extra = n - SLOTS
    if extra == 0:
        return [(i, i) for i in range(SLOTS)], dist
    order = booked[np.argsort(q[:n], kind="stable")]       # lowest attendance first
    paired = order[: 2 * extra]
    singles = sorted(set(booked) - set(paired))
    dbl_slots = np.unique(np.round(np.linspace(0, 11, extra)).astype(int))
    k = 0
    while len(dbl_slots) < extra:                           # fill if rounding collided
        if k not in dbl_slots:
            dbl_slots = np.sort(np.append(dbl_slots, k))
        k += 1
    sched = []
    for j, sl in enumerate(dbl_slots[:extra]):
        sched += [(int(paired[2 * j]), int(sl)), (int(paired[2 * j + 1]), int(sl))]
    free = [sl for sl in range(SLOTS) if sl not in set(dbl_slots[:extra].tolist())]
    sched += [(int(i), sl) for i, sl in zip(singles, free)]
    return sched, dist


# %% [markdown]
# ## Simulating one clinic session
# The physician always sees the waiting patient with the earliest slot. Waiting time counts from the later of arrival and slot time; overtime is time past minute 320.

# %%
# ---------------- discrete-event clinic day ----------------
def run_day(sched, shows, arr_off, serv, force_all=False):
    pats = []
    for qi, sl in sched:
        if force_all or shows[qi]:
            t_s = sl * SLOT_LEN
            pats.append((t_s, t_s + arr_off[qi], serv[qi]))
    booked = len(sched)
    if not pats:
        return dict(booked=booked, arrived=0, wait_total=0.0, max_wait=0.0, overtime=0.0,
                    idle_min=float(SESSION), busy_in=0.0)
    pats.sort(key=lambda x: x[1])                           # by arrival time
    waiting, t, i, busy_in, wait_total, max_wait = [], 0.0, 0, 0.0, 0.0, 0.0
    n = len(pats)
    served = 0
    while served < n:
        while i < n and pats[i][1] <= t:
            waiting.append(pats[i]); i += 1
        if not waiting:
            t = max(t, pats[i][1]); continue
        waiting.sort(key=lambda x: (x[0], x[1]))           # earliest slot first
        sched_t, arr_t, sv = waiting.pop(0)
        start = max(t, 0.0)
        w = max(0.0, start - max(arr_t, sched_t))
        wait_total += w; max_wait = max(max_wait, w)
        end = start + sv
        busy_in += max(0.0, min(end, SESSION) - min(start, SESSION))
        t = end; served += 1
    return dict(booked=booked, arrived=n, wait_total=wait_total, max_wait=max_wait,
                overtime=max(0.0, t - SESSION), idle_min=SESSION - busy_in, busy_in=busy_in)


# %% [markdown]
# ## Sessions and summaries
# `make_days` builds sessions from real test-week requests and fixes all random draws, so every policy is compared on the same sessions. `summarise` computes utilisation, wait, overtime and cost, and `paired_ci` gives an interval for the session-by-session difference between two policies.

# %%
# ---------------- day generator with common random numbers ----------------
def make_days(pool, n_days, seed, serv_mode="hangu_scaled"):
    rng = np.random.default_rng(seed)
    by_day = {d: g for d, g in pool.groupby("appt_date")}
    keys = list(by_day)
    days = []
    for _ in range(n_days):
        g = by_day[keys[rng.integers(len(keys))]]
        pick = g.sample(QUEUE, random_state=int(rng.integers(1e9)))
        days.append(dict(
            y=pick["y"].values, shows=(pick["y"].values == 0),
            q_cal=1 - pick["p_cal"].values, q_smote=1 - pick["p_smote"].values,
            q_raw=(1 - pick["p_raw"].values) if "p_raw" in pick else None,
            arr=rng.normal(ARR_MU, ARR_SD, QUEUE), serv=draw_service(rng, QUEUE, serv_mode),
            rng_seed=int(rng.integers(1e9))))
    return days


def simulate(days, policy, s=None, alpha=None, force_all=False, prob="q_cal"):
    rows = []
    for d in days:
        rng = np.random.default_rng(d["rng_seed"])
        if policy == "single":
            sched = pol_single(d)
        elif policy == "flat20":
            sched = pol_flat20(d)
        elif policy == "ev_smote":
            sched = ev_rule(d["q_smote"], rng)
        elif policy == "ev_cal":
            sched = ev_rule(d["q_cal"], rng)
        elif policy == "proposed":
            sched, dist = proposed(d[prob], s, alpha)
        r = run_day(sched, d["shows"], d["arr"], d["serv"], force_all)
        r["all_booked_showed"] = bool(all(d["shows"][qi] for qi, _ in sched))
        if policy == "proposed":
            r["pb_p_all_show"] = float(dist[-1])
            r["pb_p_over"] = float(dist[SLOTS + s + 1:].sum())
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(df, ratio=BASE_RATIO):
    c_idle_min = ratio * C_WAIT
    idle_slots = df["idle_min"] / SLOT_LEN
    cost = c_idle_min * df["idle_min"] + C_WAIT * df["wait_total"] + C_OVER * df["overtime"]
    return dict(
        booked=df["booked"].mean(), arrived=df["arrived"].mean(),
        p_arrivals_over_16=(df["arrived"] > SLOTS).mean(),
        utilisation=(df["busy_in"] / SESSION).mean(),
        idle_slots=idle_slots.mean(),
        mean_wait=df["wait_total"].sum() / max(df["arrived"].sum(), 1),
        p95_max_wait=df["max_wait"].quantile(0.95),
        overtime=df["overtime"].mean(), p_overtime=(df["overtime"] > 0).mean(),
        p95_overtime=df["overtime"].quantile(0.95),
        cost=cost.mean(), cost_series=cost.values)


def paired_ci(a, b):
    d = a - b
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    return m, m - 1.96 * se, m + 1.96 * se


# %% [markdown]
# ## Tuning s and α on the calibration week
# Each setting is run on 2,000 calibration-week sessions, and the cheapest one that stays within both limits is kept.

# %%
te = pd.read_pickle(f"{OUT}/test_probs.pkl")
ca = pd.read_pickle(f"{OUT}/calib_probs.pkl")

# ---- tune (s, alpha) on calibration-week days ----
tune_days = make_days(ca, N_TUNE, SEED)
grid = [(s, a) for s in [0, 1, 2, 3] for a in [0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]]
tune_raw = {g: simulate(tune_days, "proposed", *g) for g in grid}

def pick(ratio):
    best, best_cost = None, np.inf
    rows = []
    for g, df in tune_raw.items():
        sm = summarise(df, ratio)
        ok = sm["mean_wait"] <= CAP_WAIT and sm["overtime"] <= CAP_OVER
        rows.append(dict(s=g[0], alpha=g[1], cost=sm["cost"], mean_wait=sm["mean_wait"],
                         overtime=sm["overtime"], utilisation=sm["utilisation"],
                         booked=sm["booked"], feasible=ok))
        if ok and sm["cost"] < best_cost:
            best, best_cost = g, sm["cost"]
    return best, pd.DataFrame(rows)

best, tune_table = pick(BASE_RATIO)
tune_table.to_csv(f"{OUT}/tuning_grid.csv", index=False)
print("Tuned (s, alpha) at base ratio:", best)

# %% [markdown]
# ## All six policies on 5,000 test-week sessions

# %%
# ---- evaluate all policies on the same 5,000 test-week days ----
eval_days = make_days(te, N_EVAL, SEED + 1)
POL = {
    "1. One patient per slot (no overbooking)": ("single", {}),
    "2. Flat 20% overbook (every 4th slot)": ("flat20", {}),
    "3. Expected-value rule, SMOTE probabilities": ("ev_smote", {}),
    "4. Expected-value rule, calibrated, random placement": ("ev_cal", {}),
    "5. Proposed Poisson-binomial rule": ("proposed", dict(s=best[0], alpha=best[1])),
    "6. Proposed rule fed UNCALIBRATED probabilities (extra check)":
        ("proposed", dict(s=best[0], alpha=best[1], prob="q_raw")),
}
raw = {k: simulate(eval_days, p, **kw) for k, (p, kw) in POL.items()}
base_key = list(POL)[0]
tab = []
for k, df in raw.items():
    sm = summarise(df)
    ci_cost = paired_ci(sm["cost_series"], summarise(raw[base_key])["cost_series"])
    ci_util = paired_ci(df["busy_in"].values / SESSION, raw[base_key]["busy_in"].values / SESSION)
    tab.append({"policy": k, **{kk: v for kk, v in sm.items() if kk != "cost_series"},
                "cost_vs_P1": ci_cost, "util_gain_pp_vs_P1": tuple(100 * x for x in ci_util),
                "meets_caps": sm["mean_wait"] <= CAP_WAIT and sm["overtime"] <= CAP_OVER})
main = pd.DataFrame(tab)
print(main.drop(columns=["cost_vs_P1", "util_gain_pp_vs_P1"]).round(3).to_string())

# %% [markdown]
# ## Stress test and forecast check
# First, every booked patient is forced to attend. Second, the predicted arrival distribution is compared with what actually happened.

# %%
# ---- what if everyone shows up? ----
prop = raw[list(POL)[4]]
stress = {}
for k, (p, kw) in POL.items():
    df = simulate(eval_days, p, force_all=True, **kw)
    sm = summarise(df)
    stress[k] = dict(booked=sm["booked"], mean_wait=sm["mean_wait"], overtime=sm["overtime"],
                     p95_overtime=sm["p95_overtime"], p95_max_wait=sm["p95_max_wait"])
over_days = prop[prop["arrived"] > SLOTS + best[0]]
all_show = dict(
    pb_predicted_p_all_show=float(prop["pb_p_all_show"].mean()),
    observed_share_days_all_booked_showed=float(prop["all_booked_showed"].mean()),
    pb_predicted_p_over_16_plus_s=float(prop["pb_p_over"].mean()),
    observed_share_arrivals_over_16_plus_s=float((prop["arrived"] > SLOTS + best[0]).mean()),
    n_days_over=int(len(over_days)),
    over_days_mean_overtime=float(over_days["overtime"].mean()) if len(over_days) else None,
    over_days_mean_wait=float(over_days["wait_total"].sum() / over_days["arrived"].sum())
    if len(over_days) else None,
    stress=stress)

# calibration check of the PB arrival forecast: predicted mean arrivals vs actual
pred_arr, act_arr = [], []
for d in eval_days:
    sched, dist = proposed(d["q_cal"], *best)
    pred_arr.append(float(np.dot(np.arange(len(dist)), dist)))
    act_arr.append(int(sum(d["shows"][qi] for qi, _ in sched)))
pb_check = dict(pred_mean_arrivals=float(np.mean(pred_arr)), actual_mean_arrivals=float(np.mean(act_arr)))
# predicted vs actual distribution of arrivals (pooled)
arr_hist = pd.Series(act_arr).value_counts(normalize=True).sort_index().round(4).to_dict()

# %% [markdown]
# ## Additional checks
# A sweep over cost ratios, a different consultation-time distribution, and how many patients the rule books.

# %%
# ---- cost-ratio sweep (re-tune proposed rule at each ratio) ----
sweep = []
for ratio in [1, 3, BASE_RATIO, 10, 15]:
    b, _ = pick(ratio)
    df5 = simulate(eval_days, "proposed", *b) if b else None
    row = {"ratio": round(ratio, 2), "tuned_s": b[0] if b else None, "tuned_alpha": b[1] if b else None}
    for k, (p, kw) in list(POL.items())[:5]:
        d_ = df5 if k.startswith("5.") else raw[k]
        row[k[:2].strip(". ")] = summarise(d_, ratio)["cost"]
    sweep.append(row)
sweep = pd.DataFrame(sweep)
print(sweep.round(1).to_string())

# ---- sensitivity: service-time distribution ----
sens = []
for mode in ["hangu_scaled", "lognormal", "hangu_raw"]:
    dd = make_days(te, N_EVAL, SEED + 1, serv_mode=mode)
    for k, (p, kw) in list(POL.items())[:5]:
        sm = summarise(simulate(dd, p, **kw))
        sens.append(dict(service=mode, policy=k, utilisation=sm["utilisation"],
                         mean_wait=sm["mean_wait"], overtime=sm["overtime"], cost=sm["cost"]))
sens = pd.DataFrame(sens)

# ---- booked-count distribution for proposed ----
booked_dist = prop["booked"].value_counts(normalize=True).sort_index().round(4).to_dict()

out = dict(
    params=dict(slots=SLOTS, slot_len=SLOT_LEN, queue=QUEUE, n_tune=N_TUNE, n_eval=N_EVAL,
                c_wait=C_WAIT, c_over=C_OVER, c_idle_slot=C_IDLE_SLOT, base_ratio=BASE_RATIO,
                arrival=[ARR_MU, ARR_SD], service_scale=SCALE,
                hangu_mean=float(hangu_raw.mean()), hangu_sd=float(hangu_raw.std()),
                scaled_sd=float(hangu_scaled.std()), lognormal=[ln_mu, ln_sigma]),
    tuned=dict(s=best[0], alpha=best[1]),
    main=main.to_dict("records"), all_show=all_show, pb_check=pb_check, arrivals_hist=arr_hist,
    booked_dist=booked_dist, sweep=sweep.to_dict("records"), sensitivity=sens.to_dict("records"))
json.dump(out, open(f"{OUT}/sim_results.json", "w"), indent=1, default=float)
main.to_csv(f"{OUT}/sim_main.csv", index=False)
sens.to_csv(f"{OUT}/sim_sensitivity.csv", index=False)
sweep.to_csv(f"{OUT}/sim_cost_sweep.csv", index=False)
print(json.dumps(all_show, indent=1, default=float))
print(pb_check, booked_dist)
print(sens.round(2).to_string())

# %% [markdown]
# ## Proposed rule vs flat 20%, and a worked example
# The example shows how the overflow probability grows as each extra patient is added.

# %%
te = pd.read_pickle(f"{OUT}/test_probs.pkl")
r = json.load(open(f"{OUT}/sim_results.json")); s, a = r["tuned"]["s"], r["tuned"]["alpha"]
days = make_days(te, N_EVAL, SEED + 1)
p5 = summarise(simulate(days, "proposed", s, a)); p2 = summarise(simulate(days, "flat20"))
d5f = simulate(days, "proposed", s, a); d2f = simulate(days, "flat20")
out = {"cost_P5_minus_P2": paired_ci(p5["cost_series"], p2["cost_series"]),
       "util_P5_minus_P2_pp": tuple(100*x for x in paired_ci(d5f.busy_in.values/320, d2f.busy_in.values/320)),
       "overtime_P5_minus_P2": paired_ci(d5f.overtime.values, d2f.overtime.values)}
# predicted (PB) vs actual arrival distribution, pooled over days
pred = np.zeros(40); act = np.zeros(40)
for d in days:
    sched, dist = proposed(d["q_cal"], s, a)
    pred[:len(dist)] += dist
    act[int(sum(d["shows"][qi] for qi, _ in sched))] += 1
pred /= len(days); act /= len(days)
out["pb_vs_actual"] = {int(k): (round(pred[k], 4), round(act[k], 4)) for k in range(6, 24)}
# one worked example day
d = days[0]; sched, dist = proposed(d["q_cal"], s, a)
out["example"] = {"q_first20": np.round(d["q_cal"][:21], 3).tolist(), "n_booked": len(sched),
                  "schedule": sorted([(int(sl), int(qi), round(float(d["q_cal"][qi]), 3)) for qi, sl in sched]),
                  "p_over16": float(dist[17:].sum()), "p_all_show": float(dist[-1]),
                  "exp_arrivals": float(np.dot(np.arange(len(dist)), dist)),
                  "actual_arrivals": int(sum(d["shows"][qi] for qi, _ in sched)),
                  "day_result": run_day(sched, d["shows"], d["arr"], d["serv"])}
# step-by-step tail as patients are added on the example day
tail = []; dd = pb_dist(d["q_cal"][:16])
tail.append((16, round(float(dd[17:].sum()), 4)))
for n in range(16, 24):
    dd = pb_add(dd, d["q_cal"][n]); tail.append((n + 1, round(float(dd[17:].sum()), 4)))
out["example"]["tail_by_n"] = tail
json.dump(out, open(f"{OUT}/extra.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))

# %% [markdown]
# ## Charts

# %%
import matplotlib.pyplot as plt
from config import FIG

kk = np.arange(8, 25)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(kk - 0.2, 100 * act[kk], width=0.4, color="#999999", label="actual arrivals (2016 outcomes)")
ax.bar(kk + 0.2, 100 * pred[kk], width=0.4, color="#1f4e9c", label="Poisson-binomial forecast")
ax.axvline(16.5, color="#c0504d", lw=1, ls="--")
ax.text(16.7, ax.get_ylim()[1] * 0.9, "more than 16 = overflow", color="#c0504d", fontsize=8)
ax.set_xlabel("Patients who arrived in the session")
ax.set_ylabel("% of sessions")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "nb05_forecast_vs_actual.png", dpi=150)
plt.show()

# %%
t3 = main[["policy", "booked", "utilisation", "mean_wait", "overtime", "cost", "meets_caps"]].copy()
t3["utilisation"] = 100 * t3["utilisation"]
print(t3.round(1).to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 3))
labels = [p_[3:].split(" (")[0] for p_ in t3["policy"]]
ax.barh(labels[::-1], t3["cost"][::-1],
        color=["#1f4e9c" if ok else "#dddddd" for ok in t3["meets_caps"][::-1]], edgecolor="#555555")
ax.set_xlabel("Cost per session ($); grey = breaks a cap")
fig.tight_layout()
fig.savefig(FIG / "nb05_policy_cost.png", dpi=150)
plt.show()
print("Worked example: P(more than 16 arrive) as bookings are added:", out["example"]["tail_by_n"])
