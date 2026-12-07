"""Parameterised clinic simulator used by notebooks 06, 07 and 08.

Same logic and the same random-number streams as the simulator written out in notebook 05, so with
default settings it reproduces notebook 05 exactly (checked at the top of notebook 06). It adds what
the sensitivity and integration experiments need:
  * any session size, queue size, cost and cap
  * consultation mean / spread and arrival punctuality changes on common random numbers
  * two attendance modes, labelled everywhere:
      "observed"  - each patient attends exactly as in the 2016 data (replay)
      "simulated" - attendance drawn as Bernoulli(q_true), used only where the data cannot answer
                    (counterfactual no-show rates, counterfactual reminder assignments)
"""
import os
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd

from config import OUT, HANGU_CSV


@dataclass(frozen=True)
class P:
    slots: int = 16
    slot_len: float = 20.0
    queue: int = 32
    arr_mu: float = -10.0
    arr_sd: float = 6.0
    serv_mean: float = 17.4         # rescaled Hangu mean (min)
    serv_sd_mult: float = 1.0       # 1 = Hangu spread
    serv_mode: str = "hangu"        # hangu | lognormal
    c_idle_slot: float = 196.0
    c_wait: float = 1.50
    c_over: float = 14.70
    cap_wait: float = 10.0
    cap_over: float = 15.0

    @property
    def session(self):
        return self.slots * self.slot_len


BASE = P()
_h = None


def hangu(path=None):
    global _h
    if _h is None:
        path = path or HANGU_CSV
        _h = pd.read_csv(path)["ServTime"].values / 60.0
    return _h


def service_pool(p):
    raw = hangu()
    base = raw * (BASE.serv_mean / raw.mean())      # identical to hangu_scaled in notebook 05
    return base


# ---------------- Poisson-binomial ----------------
def pb_add(dist, q):
    new = np.zeros(len(dist) + 1)
    new[:-1] += dist * (1 - q)
    new[1:] += dist * q
    return new


def pb_dist(qs):
    d = np.array([1.0])
    for q in qs:
        d = pb_add(d, q)
    return d


# ---------------- policies: return list of (queue_index, slot) ----------------
def pol_single(p):
    return [(i, i) for i in range(p.slots)]


def pol_flat(p, pct=0.20):
    """Flat overbooking that allows `pct` of BOOKED patients to miss: slots / (1 - pct) bookings.
    pct = 0.20 with 16 slots -> 20 bookings, extras on slots 0, 4, 8, 12 (as in notebook 05)."""
    k = int(round(p.slots / (1 - pct))) - p.slots
    if k <= 0:
        return pol_single(p)
    extra = np.unique(np.floor(np.arange(k) * p.slots / k).astype(int))   # every (1/pct)-th slot
    return pol_single(p) + [(p.slots + j, int(s)) for j, s in enumerate(extra)]


def pol_ev(p, q, rng):
    n, total = 0, 0.0
    while n < len(q) and (total < p.slots or n < p.slots):
        total += q[n]; n += 1
    extra = n - p.slots
    sl = rng.choice(p.slots, size=min(extra, p.slots), replace=False) if extra > 0 else []
    return pol_single(p) + [(p.slots + j, int(s)) for j, s in enumerate(sl)]


def pol_pb(p, q, s, alpha, pairing="low-low"):
    S = p.slots
    cap_extra = int(round(0.75 * S))
    last = cap_extra - 1
    dist = pb_dist(q[:S]); n = S
    while n < len(q) and n - S < cap_extra:
        cand = pb_add(dist, q[n])
        if cand[S + s + 1:].sum() > alpha:
            break
        dist, n = cand, n + 1
    extra = n - S
    if extra == 0:
        return pol_single(p), dist
    booked = np.arange(n)
    order = booked[np.argsort(q[:n], kind="stable")]          # lowest attendance first
    if pairing == "low-low":     # two least likely attenders share a slot (minimises collisions)
        paired = order[: 2 * extra]
    else:                        # "low-high": least likely attender paired with most likely
        lows, highs = order[:extra], order[::-1][:extra]
        paired = np.empty(2 * extra, dtype=int); paired[0::2] = lows; paired[1::2] = highs
    singles = sorted(set(booked) - set(paired.tolist()))
    dbl = np.unique(np.round(np.linspace(0, last, extra)).astype(int))
    k = 0
    while len(dbl) < extra:
        if k not in dbl:
            dbl = np.sort(np.append(dbl, k))
        k += 1
    sched = []
    for j, sl in enumerate(dbl[:extra]):
        sched += [(int(paired[2 * j]), int(sl)), (int(paired[2 * j + 1]), int(sl))]
    used = set(dbl[:extra].tolist())
    free = [sl for sl in range(S) if sl not in used]
    sched += [(int(i), sl) for i, sl in zip(singles, free)]
    return sched, dist


# ---------------- discrete-event day ----------------
def run_day(p, sched, shows, arr, serv, force_all=False):
    SESSION = p.session
    pats = [(sl * p.slot_len, sl * p.slot_len + arr[qi], serv[qi]) for qi, sl in sched
            if force_all or shows[qi]]
    booked = len(sched)
    if not pats:
        return dict(booked=booked, arrived=0, wait_total=0.0, max_wait=0.0, overtime=0.0,
                    idle_min=float(SESSION), busy_in=0.0)
    pats.sort(key=lambda x: x[1])
    waiting, t, i, busy, wt, mw, served, n = [], 0.0, 0, 0.0, 0.0, 0.0, 0, len(pats)
    while served < n:
        while i < n and pats[i][1] <= t:
            waiting.append(pats[i]); i += 1
        if not waiting:
            t = max(t, pats[i][1]); continue
        waiting.sort(key=lambda x: (x[0], x[1]))
        st, at, sv = waiting.pop(0)
        start = max(t, 0.0)
        w = max(0.0, start - max(at, st)); wt += w; mw = max(mw, w)
        end = start + sv
        busy += max(0.0, min(end, SESSION) - min(start, SESSION))
        t = end; served += 1
    return dict(booked=booked, arrived=n, wait_total=wt, max_wait=mw, overtime=max(0.0, t - SESSION),
                idle_min=SESSION - busy, busy_in=busy)


# ---------------- days (common random numbers, same streams as notebook 05) ----------------
def make_days(pool, n_days, seed, queue=32, extra_cols=()):
    """Draw request queues from real days. Random streams match make_days in notebook 05.
    Arrival and service draws are stored in standard form so parameters can change without
    changing the random numbers."""
    rng = np.random.default_rng(seed)
    pool_ = service_pool(BASE)
    by_day = {d: g for d, g in pool.groupby("appt_date") if len(g) >= queue}   # skip tiny days
    keys = list(by_day)
    days = []
    for _ in range(n_days):
        g = by_day[keys[rng.integers(len(keys))]]
        pick = g.sample(queue, random_state=int(rng.integers(1e9)))
        z_arr = rng.normal(-10.0, 6.0, queue)            # same draw as notebook 05
        serv = rng.choice(pool_, queue)                  # same draw as notebook 05
        d = dict(y=pick["y"].values, q_cal=1 - pick["p_cal"].values,
                 z_arr=(z_arr + 10.0) / 6.0, serv0=serv, rng_seed=int(rng.integers(1e9)))
        if "p_smote" in pick:
            d["q_smote"] = 1 - pick["p_smote"].values
        if "p_raw" in pick:
            d["q_raw"] = 1 - pick["p_raw"].values
        for c in extra_cols:
            d[c] = pick[c].values
        # independent stream for simulated attendance (does not disturb the streams above)
        d["u_att"] = np.random.default_rng(d["rng_seed"] + 7).random(queue)
        days.append(d)
    return days


def day_inputs(p, d):
    arr = p.arr_mu + p.arr_sd * d["z_arr"]
    m0 = BASE.serv_mean
    serv = d["serv0"] * (p.serv_mean / m0)
    if p.serv_sd_mult != 1.0:
        mu = p.serv_mean
        serv = np.maximum(1.0, mu + p.serv_sd_mult * (serv - mu))
    return arr, serv


def simulate(p, days, policy, s=0, alpha=0.30, prob="q_cal", attendance="observed",
             q_true="q_cal", force_all=False, pct=0.20, pairing="low-low"):
    """attendance: 'observed' replays real outcomes; 'simulated' draws Bernoulli(d[q_true])."""
    rows = []
    for d in days:
        rng = np.random.default_rng(d["rng_seed"])
        if attendance == "observed":
            shows = d["y"] == 0
        else:
            shows = d["u_att"] < d[q_true]
        if policy == "single":
            sched = pol_single(p)
        elif policy == "flat":
            sched = pol_flat(p, pct)
        elif policy == "ev":
            sched = pol_ev(p, d[prob], rng)
        elif policy == "pb":
            sched, dist = pol_pb(p, d[prob], s, alpha, pairing)
        else:
            raise ValueError(policy)
        arr, serv = day_inputs(p, d)
        r = run_day(p, sched, shows, arr, serv, force_all)
        if policy == "pb":
            r["pb_p_over"] = float(dist[p.slots + s + 1:].sum())
            r["pb_exp_arr"] = float(np.dot(np.arange(len(dist)), dist))
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(p, df, c_idle_slot=None):
    c_idle_min = (c_idle_slot if c_idle_slot is not None else p.c_idle_slot) / p.slot_len
    cost = c_idle_min * df["idle_min"] + p.c_wait * df["wait_total"] + p.c_over * df["overtime"]
    mw = df["wait_total"].sum() / max(df["arrived"].sum(), 1)
    ot = df["overtime"].mean()
    return dict(booked=df["booked"].mean(), arrived=df["arrived"].mean(),
                utilisation=(df["busy_in"] / p.session).mean(), idle_slots=(df["idle_min"] / p.slot_len).mean(),
                mean_wait=mw, overtime=ot, p_overtime=(df["overtime"] > 0).mean(),
                p95_overtime=df["overtime"].quantile(0.95), p95_max_wait=df["max_wait"].quantile(0.95),
                cost=cost.mean(), meets_caps=bool(mw <= p.cap_wait and ot <= p.cap_over), _cost=cost.values)


GRID = [(0, 0.0)] + [(s, a) for s in [0, 1, 2, 3] for a in [0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]]   # (0, 0.0) = no overbooking


def tune(p, days, prob="q_cal", attendance="observed", q_true="q_cal", grid=GRID, c_idle_slot=None, pairing="low-low"):
    """Cheapest (s, alpha) meeting both caps on tuning days. Returns (best, table)."""
    best, bc, rows = None, np.inf, []
    for s, a in grid:
        sm = summarise(p, simulate(p, days, "pb", s, a, prob, attendance, q_true, pairing=pairing), c_idle_slot)
        rows.append(dict(s=s, alpha=a, cost=sm["cost"], mean_wait=sm["mean_wait"], overtime=sm["overtime"],
                         utilisation=sm["utilisation"], booked=sm["booked"], feasible=sm["meets_caps"]))
        if sm["meets_caps"] and sm["cost"] < bc:
            best, bc = (s, a), sm["cost"]
    return best, pd.DataFrame(rows)


def paired_ci(a, b):
    d = np.asarray(a) - np.asarray(b)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    return float(m), float(m - 1.96 * se), float(m + 1.96 * se)


def clean(sm):
    return {k: (round(float(v), 4) if not isinstance(v, (bool, np.bool_)) else bool(v))
            for k, v in sm.items() if not k.startswith("_")}
