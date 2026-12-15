"""Download the public UCI Online Retail workbook into data/raw/."""
from pathlib import Path
from urllib.request import urlretrieve

PROJECT = Path(__file__).resolve().parent
DEST = PROJECT / "data" / "raw" / "Online_Retail.xlsx"
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"

DEST.parent.mkdir(parents=True, exist_ok=True)
if DEST.exists() and DEST.stat().st_size > 1_000_000:
    print(f"Dataset is already downloaded: {DEST}")
else:
    print("Downloading the 22.6 MB public dataset from the UCI repository...")
    urlretrieve(URL, DEST)
    print(f"Saved dataset to: {DEST}")
