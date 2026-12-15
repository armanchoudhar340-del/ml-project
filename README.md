# Case Study 39 — Bias–Variance Diagnosis

An end-to-end Machine Learning Fundamentals project with the required report, presentation, source code, working Streamlit app, and a public retail-data demo.

## What the app does

- **Assignment case:** compares the case-study's illustrative A/B/C errors, explains the diagnosis, and includes an MAE calculator.
- **Real-data project:** loads weekly sales from the UCI Online Retail workbook, shows basic EDA, trains three regression models, evaluates a chronological holdout, compares a last-week baseline, draws learning curves, and displays a selectable next-week prediction.

The assignment supplies no company dataset. Its A/B/C table therefore uses explicitly illustrative values. The UCI analysis is a separate, reproducible coding example and does not represent the case-study team's actual models.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python3 download_data.py
streamlit run app.py
```

Streamlit opens the local app, normally at `http://localhost:8501`. See [DEPLOY_STREAMLIT_HINGLISH.md](DEPLOY_STREAMLIT_HINGLISH.md) for the classroom demo and Community Cloud deployment steps.

## Dataset

The project uses [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail), a historical UK online retailer transaction dataset. The downloaded workbook is in `data/raw/Online_Retail.xlsx`; `download_data.py` fetches it from UCI if it is missing. The analysis excludes cancellation invoices and nonpositive quantities, groups one product into Monday-start weeks, fills missing weeks with zero, and uses a chronological 80/20 split.

## Main files

- `app.py` — Streamlit interface.
- `07_real_data_project.py` — data cleaning, feature creation, models, metrics, and learning curves.
- `download_data.py` — UCI dataset downloader.
- `requirements.txt` — Python dependencies.
- `PROJECT_GUIDE_HINGLISH.md` — student-friendly project and code walkthrough.
- `01_Solution_Report.pdf` and `02_Presentation.pptx` — assignment deliverables.

## Limitations

The UCI data covers one retailer and roughly one year. Missing product-weeks are treated as zero sales, so no demand cannot be distinguished from stockouts. In the current chronological test, demand shifts upward and the models do not beat the last-week baseline; treat this as a warning about time shift and limited history, not a production-ready forecast.
