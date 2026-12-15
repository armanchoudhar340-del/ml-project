# Project ko kaise run aur explain karna hai

## 1. Is folder mein kya hai

Is project ke do alag parts hain:

1. **Assignment answer:** report, presentation, error table aur speaking notes. Assignment ne company ka dataset nahi diya, isliye A/B/C ke numbers example assumptions hain.
2. **Real-data coding demo:** UCI se public retail transactions download kiye hain. Python code unse ek product ki weekly demand banata hai, 3 simple models train karta hai, chronological test par compare karta hai, aur naya CSV/chart/summary banata hai.

Dono parts ko mix mat karna. Public UCI retailer ke models company ke imaginary Models A, B, C nahi hain. UCI experiment extra practical demonstration hai.

## 2. Dataset kahan se aaya

Official source: [UCI Machine Learning Repository – Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail). Isme ek UK online retailer ke 2010–2011 transaction records hain. Dataset workbook `data/raw/Online_Retail.xlsx` mein download hai. `download_data.py` wahi official file dobara download kar sakta hai.

Important columns: `InvoiceNo`, `StockCode`, `Quantity`, aur `InvoiceDate`. `InvoiceNo` agar C se shuru ho to cancellation maana; negative/zero quantity ko sale demand se exclude kiya. Code ne us product ko chuna jiske sabse zyada alag-alag weeks mein positive sales thi. Missing product-weeks ko zero units maana.

## 3. Mac par project chalane ke steps

Terminal kholo, phir:

```bash
cd ~/Downloads/ml-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python3 download_data.py
python3 07_real_data_project.py
```

Dataset pehle se folder mein hai, isliye download step kahega ki file already available hai. Run ke baad yeh files refresh/create hongi:

- `08_real_data_results.csv` — A/B/C model metrics aur persistence baseline ke against pattern label.
- `09_real_data_learning_curves.svg` — train rows badhne par training/validation MAE ka chart. Browser mein khol sakte ho.
- `10_real_data_summary.txt` — selected product, data cleaning counts, split aur limitations.

Original assignment ka sample code standard Python se alag se chalana ho:

```bash
python3 05_demo_code.py
```

## 4. Code simple shabdon mein kya karta hai

1. Excel workbook kholta hai aur transactions read karta hai.
2. Cancellation aur nonpositive quantity rows hatata hai.
3. Product choose karke sales ko Monday-start weeks mein sum karta hai; beech ke missing weeks ko zero banata hai.
4. Pichhle hafton ke lag features banata hai. Kisi forecast feature mein usi ya future week ki demand nahi jaati.
5. Pehle 80% weeks se train karta hai, aakhri 20% ko chronological test rakhta hai.
6. **A:** simple trend-only linear regression (ordinary least squares). **B:** deeper CART regression tree. **C:** lag + seasonal features ke saath regularized ridge regression.
7. Persistence baseline bhi check karta hai: agle hafte ka forecast = pichhle hafte ki actual demand.
8. MAE calculate karta hai, learning curves banata hai, aur outputs save karta hai.

Ek-week-ahead rolling evaluation mein pichhle hafte ki actual demand agle haftay ke lag feature ke roop mein available hai. Ye live forecasting mein tabhi sahi hai jab har hafte actual sales aa chuki hon.

## 5. Real-data result ko kaise samjhana hai

Current run mein test period ka average demand training se kaafi zyada hai. Teenon models last-week persistence baseline ko test period mein beat nahi karte. Isliye code isse seedha “B overfit hai” nahi kehta; pehle possible seasonal/time shift check karne ko kehta hai. Dataset lagbhag ek saal ka hai, isliye long-term seasonality aur future accuracy par strong claim nahi karna.

Missing week ko zero maana stockout aur no-sale ko alag nahi karta. Data mein stock availability field nahi hai. Is limitation ko Q&A mein honestly batana.

## 6. Teacher ko kya bolna hai

“Assignment ke official case mein dataset nahi diya tha, so report mein diye gaye teen MAE patterns illustrative assumptions hain. Reproducibility dikhane ke liye maine official UCI Online Retail data ka separate Python demo add kiya. Us demo mein chronological 80/20 split, weekly demand, MAE, three model styles aur last-week baseline compare hote hain. UCI test period demand level training se badla, aur models baseline ko beat nahi kar sake, so real-data example hume time shift check karna sikhata hai. Ye UCI result imaginary company ke Model A/B/C ka measured result nahi hai.”

## 7. Model, bias, variance — simple explanation

- **High bias:** train aur test dono par error zyada, kyunki model ya inputs important pattern nahi pakad rahe.
- **High variance:** train error bahut kam, test error bahut zyada; model training data par zyada fit ho sakta hai.
- **Time shift/noise:** future period ka demand pattern alag hai ya input data demand ko represent nahi karta. Isko bias/variance bolne se pehle check karo.
- **MAE:** har week `abs(actual - forecast)` nikaalo aur unka average lo. Units wahi rahte hain jo demand ke units hain.

## 8. Agla professional improvement

Agar teacher actual forecasting extension maange, next version mein multiple top products ko panel format mein forecast karo, stockout/availability data jodo, aur several rolling time folds compare karo. Is public workbook ke ek-year history ko hi dekhkar production deployment recommend mat karna.


## Streamlit app

`app.py` is the working Streamlit interface. It has an assignment-case screen with a comparison table and interactive MAE calculator, and a real-data screen that loads the workbook, performs EDA, trains and scores A/B/C, compares a persistence baseline, plots validation learning curves, and lets you select a model to see its next-week point forecast. Run/deploy steps are in `DEPLOY_STREAMLIT_HINGLISH.md`.
