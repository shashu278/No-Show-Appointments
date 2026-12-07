# Appointment No-Show Prediction, Reminder Effects and Overbooking

CS 668 Analytic Capstone, Pace University. Shashank Nadimatla and Sheshadri Naidu Kavuturu.

This project predicts which outpatient bookings will be no-shows and estimates how much SMS reminders reduce no-shows. It then uses the calibrated probabilities in a Poisson-binomial overbooking rule and tests that rule in a discrete-event clinic simulation. The data are 110,527 appointments from Vitória, Brazil (2016), together with real consultation times from a clinic in Hangu, China.

## Setup

1. Install Python 3.13.
2. From this folder, create an environment and install the libraries:

   ```
   python -m venv .venv
   .venv\Scripts\activate          (Windows)
   source .venv/bin/activate       (Mac / Linux)
   pip install -r requirements.txt
   ```

3. Put the two data files in `data/`:

   | File | Source |
   | --- | --- |
   | `KaggleV2-May-2016.csv` | Kaggle, "Medical Appointment No Shows": https://www.kaggle.com/datasets/joniarroba/noshowappointments |
   | `Data.csv` | Hangu clinic consultation times: https://github.com/fenghaolin/HanguData |

## Running

Open the notebooks in Jupyter or VS Code and run them in order. Each notebook reads what the earlier ones saved in `out/`.

| # | Notebook | What it does |
| --- | --- | --- |
| 01 | `01_data_preparation` | Cleaning, lead-time split into walk-ins and advance bookings, leak-free patient history, date splits |
| 02 | `02_prediction_calibration` | Five model families, Platt / isotonic / Venn-Abers calibration, leakage test, walk-in model |
| 03 | `03_sms_effect` | Reminder effect: AIPW, IPTW, X-learner, effect by group, natural experiment on outage days |
| 04 | `04_sms_sensitivity` | Repeated runs, hidden-confounding checks (E-value, tipping point, benchmarking), placebo tests, regression-adjusted natural experiment |
| 05 | `05_overbooking_simulation` | Poisson-binomial booking rule, clinic simulation, six policies, stress test |
| 06 | `06_repeated_experiments` | Rolling time windows, repeated cross-validation, training seeds, simulation replications |
| 07 | `07_simulation_sensitivity` | One-way sensitivity analysis, clinic no-show rates from 10% to 45%, value of a better model |
| 08 | `08_reminders_and_overbooking` | DR-learner, reminder targeting, combined reminder and booking policies |
| 09 | `09_summary_figures` | The two summary figures, saved to `figures/` |
| 10 | `10_poster_figures` | Poster-size versions of the main results and the system architecture diagram (`figures/poster_*`) |

The full run takes about 30 minutes; notebook 07 is the longest, at about 11 minutes. The notebooks are saved with their outputs, so the results can be read without running anything.

## Files

```
config.py            paths (data/, out/, figures/) and the random seed (668)
sms_common.py        sections 0-3 of notebook 03 (cohort and cross-fitted models), imported by notebooks 04 and 08
simcore.py           parameterised clinic simulator used by notebooks 06-08
book_hour_table.csv  sine/cosine of the 1,440 possible booking times (see Notes)
01-10 *.ipynb        the analysis, in order
py_versions/         the same notebooks as .py files (run from this folder, e.g. python py_versions/01_data_preparation.py)
data/                input data (not included)
out/                 results written by the notebooks (json, csv, pkl)
figures/             charts drawn by the notebooks
```

## Notes

- **Observed vs simulated attendance.** In the main simulation, every patient attends or misses exactly as recorded in 2016. Attendance is simulated from probabilities only where the data cannot answer the question: other clinic no-show rates, and reminder policies that were never used. Wait, overtime, idle time and cost always come from the simulator.
- **Reproducibility.** Every random step uses seed 668. LightGBM runs with `force_row_wise=True, deterministic=True`, and the booking-hour features come from a fixed table, because `np.sin` and `np.cos` can differ in the last bit between Windows and Linux, and LightGBM is sensitive to that. One part can still differ slightly between machines: the SMOTE comparison model, where nearest-neighbour ties can resolve differently.
- **Assumed values.** The costs per waiting minute ($1.50) and per overtime minute ($14.70), and the $0.05 cost per SMS, are assumptions. The idle-slot cost ($196) comes from Kheirkhah et al. (2016).
