"""Paths and the random seed shared by every notebook.

Put the two data files in the data/ folder (see README.md), or change DATA below.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "out"          # every result file is written here
FIG = ROOT / "figures"      # every chart is written here

NOSHOW_CSV = DATA / "KaggleV2-May-2016.csv"   # Kaggle "Medical Appointment No Shows", 110,527 rows
HANGU_CSV = DATA / "Data.csv"                 # Hangu clinic consultation times, 6,637 rows

SEED = 668

OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
