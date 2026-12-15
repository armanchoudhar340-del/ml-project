# Streamlit app run aur deploy guide

## Local demo (teacher ke saamne)

Project folder mein Terminal kholkar:

```bash
cd ~/Downloads/ml-project
source .venv/bin/activate
streamlit run app.py
```

Browser mein Streamlit ka local address khulega (usually `http://localhost:8501`). App mein do modes hain:

- **Assignment case:** illustrative A/B/C diagnosis, comparison chart, aur interactive MAE calculator.
- **Run real-data ML project:** UCI transactions se EDA, trained models, time-based test, baseline, learning curves, aur CSV download.

App ko band karne ke liye Terminal mein `Ctrl+C` dabao.

## First-time setup

Agar `.venv` abhi nahi bana:

```bash
cd ~/Downloads/ml-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python3 download_data.py
streamlit run app.py
```

Dataset pehle se `data/raw/Online_Retail.xlsx` mein hai. `download_data.py` missing ho to official UCI file download karta hai.

## Streamlit Community Cloud par deploy

Cloud deployment ke liye project ko GitHub repository se connect karna hota hai. Is folder mein `app.py`, `requirements.txt`, `.streamlit/config.toml`, model script aur dataset file rakho.

1. GitHub par repository banao aur app, requirements, `.streamlit/config.toml`, `07_real_data_project.py`, download script, aur dataset/data-download setup upload/push karo. GitHub repository ka access public karne se pehle soch lo; Streamlit Community Cloud public ya connected private repositories dono se deploy kar sakta hai.
2. Streamlit Community Cloud mein GitHub account connect karo.
3. **Create app** chuno, repository, branch (usually `main`) aur main file `app.py` select karo.
4. Python version ko local environment jaisa rakho (iss project ko Python 3.14 par test kiya ja raha hai); Streamlit ke current docs ke mutabik Cloud mein Python version choose kiya ja sakta hai. Phir deploy karo.
5. Build logs mein successful start dekho; app URL teacher ko share karo.

`data/raw/Online_Retail.xlsx` ~23 MB hai, GitHub ki 100 MB single-file limit se chhota hai. Agar teacher/public repo mein raw workbook nahi rakhna ho, workbook ko commit na karo; app ke real-data mode mein **Download the official UCI dataset** button se runtime par download kar sakte ho. Public app mein dataset source ko UCI ke roop mein credit karo.

## Teacher ke saamne demo flow

1. Assignment case mode mein Model A/B/C table aur diagnosis explain karo.
2. MAE calculator se `10, 12, 8, 15` actual aur `8, 15, 7, 14` forecast enter karo; result `1.75 units` aayega.
3. Real-data mode mein weekly demand chart aur cleaned-row counts dikhao.
4. Train/test table ko persistence baseline se compare karo.
5. Batao ki public dataset ka test demand training se badla, isliye is run ko company case ke fictional A/B/C errors nahi kehte.
6. Live demo fail ho to pehle se bana hua `08_real_data_results.csv`, `09_real_data_learning_curves.svg`, aur `10_real_data_summary.txt` backup screenshots/results ke roop mein dikhao.

App ke real-data mode mein ab A/B/C select karke next week ka one-step point forecast bhi dekh sakte ho. Forecast ke baad test MAE aur last-week baseline dikhana zaroori hai; current dataset result mein models baseline se achhe nahi the, so demo forecast ko guaranteed business forecast mat kehna.
