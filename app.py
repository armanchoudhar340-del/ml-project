"""Streamlit app for Case Study 39: bias–variance diagnosis for demand forecasting."""
from pathlib import Path
import importlib.util
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "raw" / "Online_Retail.xlsx"
MODEL_FILE = ROOT / "07_real_data_project.py"

st.set_page_config(
    page_title="Demand Forecasting Model Diagnosis",
    page_icon="📦",
    layout="wide",
)


def load_model_module():
    spec = importlib.util.spec_from_file_location("real_data_project", MODEL_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@st.cache_data(show_spinner="Reading transactions and training the models…")
def analyze_real_data(data_path: str, modified_time: float):
    """Load, clean, build features, train, and test models; cached by file version."""
    model = load_model_module()
    code, description, total_units, weekly, cleaning = model.load_top_product_weekly_demand(data_path)
    weeks = [week for week, _ in weekly]
    values = model.np.asarray([quantity for _, quantity in weekly], dtype=float)
    if len(values) < 20:
        raise ValueError(f"Only {len(values)} weekly buckets were found; at least 20 are needed.")

    targets = model.np.arange(4, len(values))
    y = values[targets]
    features = model.make_features(values, targets)
    split = int(len(targets) * 0.8)
    train_idx, test_idx = targets[:split], targets[split:]
    y_train, y_test = y[:split], y[split:]

    base_train = values[train_idx - 1]
    base_test = values[test_idx - 1]
    baseline_train_mae = model.mae(y_train, base_train)
    baseline_test_mae = model.mae(y_test, base_test)

    rows = []
    curves = []
    for name in ("A", "B", "C"):
        x_train = features[name][:split]
        x_test = features[name][split:]
        train_pred, test_pred = model.fit_predict(name, x_train, y_train, x_test)
        train_error = model.mae(y_train, train_pred)
        test_error = model.mae(y_test, test_pred)
        model_type = {
            "A": "Trend-only linear regression",
            "B": "Deep CART regression tree",
            "C": "Regularized lag + seasonal regression",
        }[name]
        rows.append({
            "Model": f"Model {name}",
            "Algorithm": model_type,
            "Training MAE": train_error,
            "Test MAE": test_error,
            "Train–test gap": test_error - train_error,
            "Test diagnosis": model.classify(
                train_error, test_error, baseline_train_mae, baseline_test_mae
            ),
        })

        train_curve, test_curve = [], []
        for fraction in (0.30, 0.50, 0.70, 1.00):
            count = max(5, int(len(y_train) * fraction))
            fit_x, fit_y = x_train[:count], y_train[:count]
            fit_train, fit_test = model.fit_predict(name, fit_x, fit_y, x_test)
            train_curve.append(model.mae(fit_y, fit_train))
            test_curve.append(model.mae(y_test, fit_test))
        for fraction, train_mae, test_mae in zip((30, 50, 70, 100), train_curve, test_curve):
            curves.append({
                "Training examples (%)": fraction,
                "Model": f"Model {name}",
                "Training MAE": train_mae,
                "Validation MAE": test_mae,
            })

    # After evaluation, refit each model on all observed weeks and forecast one week ahead.
    future_index = model.np.asarray([len(values)])
    future_features = model.make_features(values, future_index)
    next_week_forecasts = {}
    for name in ("A", "B", "C"):
        _, predicted = model.fit_predict(name, features[name], y, future_features[name])
        # Demand cannot be negative; apply a zero floor to the point forecast.
        next_week_forecasts[f"Model {name}"] = max(0.0, float(predicted[0]))
    next_week_forecasts["Last-week baseline"] = float(values[-1])

    weekly_frame = pd.DataFrame({"Week": pd.to_datetime(weeks), "Demand (units)": values})
    return {
        "product": code,
        "description": description,
        "total_units": total_units,
        "weekly": weekly_frame,
        "cleaning": cleaning,
        "train_weeks": len(train_idx),
        "test_weeks": len(test_idx),
        "train_mean": float(model.np.mean(y_train)),
        "test_mean": float(model.np.mean(y_test)),
        "baseline_train": baseline_train_mae,
        "baseline_test": baseline_test_mae,
        "results": pd.DataFrame(rows),
        "curves": pd.DataFrame(curves),
        "next_week_forecasts": next_week_forecasts,
        "next_week_date": (pd.to_datetime(weeks[-1]) + pd.Timedelta(days=7)).date(),
    }


def show_assignment_case():
    st.subheader("Assignment case: the stated example patterns")
    st.caption("These are the assignment's illustrative values, not results from the downloaded retailer dataset.")
    data = pd.DataFrame([
        {"Model": "Model A", "Training MAE": 18, "Test MAE": 20,
         "Diagnosis": "Possible high bias / underfitting", "First action": "Check data and add useful features gradually"},
        {"Model": "Model B", "Training MAE": 2, "Test MAE": 24,
         "Diagnosis": "Possible high variance / overfitting", "First action": "Check leakage; regularize or simplify"},
        {"Model": "Model C", "Training MAE": 10, "Test MAE": 12,
         "Diagnosis": "Balanced candidate", "First action": "Keep as benchmark; inspect segments"},
    ])
    st.dataframe(data, hide_index=True, use_container_width=True)
    chart = data.set_index("Model")[["Training MAE", "Test MAE"]]
    st.bar_chart(chart, y_label="Illustrative MAE (units)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Simple reading**")
        st.markdown("- A: both errors high and close → check underfitting or missing signal.")
        st.markdown("- B: training error tiny, test error high → check overfitting and leakage.")
        st.markdown("- C: errors moderate and close → keep as a baseline candidate.")
    with col2:
        st.markdown("**Next action**")
        st.markdown("First check the time split and feature availability. Then change one model factor at a time and compare on the same rolling weeks.")

    with st.expander("Try the MAE calculation"):
        st.write("MAE = average of |actual − forecast|. Enter comma-separated numbers.")
        actual_text = st.text_input("Actual demand", "10, 12, 8, 15", key="case_actual")
        forecast_text = st.text_input("Forecast demand", "8, 15, 7, 14", key="case_forecast")
        if st.button("Calculate MAE", key="calc_mae"):
            try:
                actual = [float(x.strip()) for x in actual_text.split(",")]
                forecast = [float(x.strip()) for x in forecast_text.split(",")]
                if not actual or len(actual) != len(forecast):
                    st.error("Actual aur forecast lists mein equal count hona chahiye.")
                else:
                    value = sum(abs(a - p) for a, p in zip(actual, forecast)) / len(actual)
                    st.success(f"MAE = {value:.2f} units")
            except ValueError:
                st.error("Please enter numbers separated by commas, for example: 10, 12, 8")


def show_real_data():
    st.subheader("Real-data project: UCI Online Retail")
    st.caption("Actual public historical transactions. This experiment is separate from the assignment's illustrative A/B/C scores.")
    if not DATA_FILE.exists():
        st.warning("Dataset file is not in data/raw yet.")
        if st.button("Download the official UCI dataset"):
            import subprocess
            result = subprocess.run([sys.executable, str(ROOT / "download_data.py")], capture_output=True, text=True)
            if result.returncode == 0:
                st.success(result.stdout.strip())
                st.rerun()
            else:
                st.error(result.stderr or "Dataset download failed.")
        st.markdown("Source: [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)")
        return

    try:
        analysis = analyze_real_data(str(DATA_FILE), DATA_FILE.stat().st_mtime)
    except Exception as exc:
        st.error(f"Could not load or analyze the dataset: {exc}")
        st.info("Try running `python3 download_data.py` in the project folder, then refresh this page.")
        return

    st.markdown(f"**Selected product:** {analysis['description']} (`{analysis['product']}`)")
    st.caption("Chosen by widest number of active weeks; cancellations and nonpositive quantities are removed. Missing weeks are filled with zero sales.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Weekly buckets", len(analysis["weekly"]))
    k2.metric("Train / test", f"{analysis['train_weeks']} / {analysis['test_weeks']} weeks")
    k3.metric("Train mean demand", f"{analysis['train_mean']:.0f} units/week")
    k4.metric("Test mean demand", f"{analysis['test_mean']:.0f} units/week")

    st.markdown("#### Exploratory data analysis")
    st.line_chart(analysis["weekly"].set_index("Week"), y="Demand (units)", use_container_width=True)
    q = analysis["cleaning"]
    clean_cols = st.columns(3)
    clean_cols[0].metric("Positive sale rows", f"{q['valid_positive_sale_rows']:,}")
    clean_cols[1].metric("Cancellations skipped", f"{q['cancelled_invoice_rows_skipped']:,}")
    clean_cols[2].metric("Returns / zero rows skipped", f"{q['nonpositive_quantity_rows_skipped']:,}")

    st.markdown("#### Train and test performance")
    st.caption("Chronological 80/20 split. One-step-ahead test predictions use the previous observed weeks as lag features.")
    st.dataframe(analysis["results"].round(2), hide_index=True, use_container_width=True)
    base_a, base_b = st.columns(2)
    base_a.metric("Last-week baseline · train MAE", f"{analysis['baseline_train']:.2f}")
    base_b.metric("Last-week baseline · test MAE", f"{analysis['baseline_test']:.2f}")
    st.bar_chart(analysis["results"].set_index("Model")[["Training MAE", "Test MAE"]], y_label="MAE (units)")

    st.markdown("#### Next-week demand prediction")
    forecast_model = st.selectbox(
        "Choose a trained model",
        list(analysis["next_week_forecasts"].keys()),
    )
    forecast_value = analysis["next_week_forecasts"][forecast_model]
    st.metric(f"Forecast for week of {analysis['next_week_date']}", f"{forecast_value:,.0f} units")
    st.caption("Each ML model is refit on all observed weeks for this one-step demo. The test results above are still the evidence to use when judging reliability; current models did not beat the last-week baseline on this test period.")

    st.markdown("#### Learning curves")
    curves = analysis["curves"]
    pivot = curves.pivot(index="Training examples (%)", columns="Model", values="Validation MAE")
    st.line_chart(pivot, y_label="Validation MAE (units)")
    st.caption("Validation MAE only is shown for model comparison. The CSV output also includes training curves.")

    with st.expander("How the models and features work"):
        st.markdown("- **A:** trend-only linear regression. Simple baseline; may miss weekly patterns.\n- **B:** deeper CART regression tree using recent lags and rolling mean. Flexible and can overfit.\n- **C:** regularized regression using lags plus a yearly sine/cosine feature.\n- **Metrics:** MAE is average absolute forecast error in units; lower is better.\n- **Baseline:** predict next week using the most recent observed week's demand.")
    with st.expander("Data limitations to mention in your presentation"):
        st.markdown("- Dataset covers one historical UK retailer and about one year, not the case-study team's own demand.\n- Missing weeks are treated as zero sales; this cannot distinguish no demand from an item being out of stock.\n- A test-period demand shift can make every model worse. A large train–test gap alone does not prove overfitting.")

    st.download_button(
        "Download real-data model results (CSV)",
        data=analysis["results"].to_csv(index=False).encode("utf-8"),
        file_name="real_data_model_results.csv",
        mime="text/csv",
    )


st.title("Demand Forecasting Model Diagnosis")
st.write("Case Study 39 · Bias–Variance Diagnosis · Machine Learning Fundamentals")
st.info("The assignment scenario uses illustrative errors because it supplied no company dataset. The UCI tab runs a separate real-data ML experiment.")
mode = st.radio("Choose what to explore", ["Assignment case", "Run real-data ML project"], horizontal=True)
if mode == "Assignment case":
    show_assignment_case()
else:
    show_real_data()

st.divider()
st.caption("Student project demo · Models are educational examples, not a production inventory forecast.")
