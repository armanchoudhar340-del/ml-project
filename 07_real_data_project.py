"""Case Study 39: a small end-to-end demand-forecasting project on real data.

Dataset: UCI Online Retail (one UK online retailer, Dec 2010-Dec 2011).
This script builds a weekly demand series for the product with the largest
positive sales quantity, then compares three models with a chronological split.

Install requirements: python3 -m pip install -r requirements.txt
Run: python3 download_data.py && python3 07_real_data_project.py
"""
from pathlib import Path
from datetime import datetime, date, timedelta
from collections import defaultdict
import csv
import math
import sys

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "raw" / "Online_Retail.xlsx"


def text(value):
    return "" if value is None else str(value).strip()


def stock_code(value):
    # Excel can sometimes expose a number-like stock code as a float.
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return text(value)


def load_top_product_weekly_demand(path):
    """Read transactions, clean them, choose top item, and aggregate by week."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    rows = sheet.iter_rows(values_only=True)
    header = next(rows)
    columns = {text(name): i for i, name in enumerate(header)}
    needed = ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate"]
    missing = [name for name in needed if name not in columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    quantities = defaultdict(float)
    active_weeks = defaultdict(set)
    descriptions = {}
    daily = defaultdict(float)
    valid_rows = 0
    skipped_cancelled = 0
    skipped_nonpositive = 0
    skipped_bad_date = 0

    for row in rows:
        invoice = text(row[columns["InvoiceNo"]])
        code = stock_code(row[columns["StockCode"]])
        if not code:
            continue
        if invoice.upper().startswith("C"):
            skipped_cancelled += 1
            continue
        try:
            qty = float(row[columns["Quantity"]])
        except (TypeError, ValueError):
            continue
        # Negative/zero quantities include returned or non-sale rows.
        if qty <= 0:
            skipped_nonpositive += 1
            continue
        raw_date = row[columns["InvoiceDate"]]
        if isinstance(raw_date, datetime):
            when = raw_date
        elif isinstance(raw_date, date):
            when = datetime.combine(raw_date, datetime.min.time())
        else:
            try:
                when = datetime.fromisoformat(text(raw_date))
            except ValueError:
                skipped_bad_date += 1
                continue
        quantities[code] += qty
        active_weeks[code].add(when.date() - timedelta(days=when.weekday()))
        daily[(code, when.date())] += qty
        valid_rows += 1
        if "Description" in columns and code not in descriptions:
            descriptions[code] = text(row[columns["Description"]])

    workbook.close()
    if not quantities:
        raise ValueError("No usable positive sales were found in the workbook.")
    chosen = max(quantities, key=lambda item: (len(active_weeks[item]), quantities[item]))
    chosen_days = {day: total for (code, day), total in daily.items() if code == chosen}
    first = min(chosen_days)
    last = max(chosen_days)
    first_week = first - timedelta(days=first.weekday())
    last_week = last - timedelta(days=last.weekday())
    weekly = []
    week = first_week
    while week <= last_week:
        week_end = week + timedelta(days=7)
        units = sum(qty for day, qty in chosen_days.items() if week <= day < week_end)
        weekly.append((week, units))
        week = week_end

    cleaning = {
        "valid_positive_sale_rows": valid_rows,
        "cancelled_invoice_rows_skipped": skipped_cancelled,
        "nonpositive_quantity_rows_skipped": skipped_nonpositive,
        "unparsed_date_rows_skipped": skipped_bad_date,
    }
    return chosen, descriptions.get(chosen, ""), quantities[chosen], weekly, cleaning


def make_features(values, target_indices):
    """Build three feature sets using only information known before each week."""
    rows = {"A": [], "B": [], "C": []}
    for t in target_indices:
        lag1, lag2, lag4 = values[t-1], values[t-2], values[t-4]
        last4 = values[t-4:t]
        mean4 = sum(last4) / 4
        week_angle = 2 * math.pi * (t % 52) / 52
        rows["A"].append([1.0, float(t)])  # trend only: intentionally simple
        rows["B"].append([1.0, lag1, lag2, lag4, mean4])  # flexible tree inputs
        rows["C"].append([1.0, lag1, lag2, lag4, mean4,
                          math.sin(week_angle), math.cos(week_angle)])
    return {key: np.asarray(value, dtype=float) for key, value in rows.items()}


def fit_ridge(x, y, alpha):
    """Solve a tiny ridge regression; first column is intercept, left unpenalized."""
    penalty = np.eye(x.shape[1]) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def ridge_predict(x_train, y_train, x_eval, alpha):
    # Standardize all non-intercept columns using training data only.
    mean = x_train[:, 1:].mean(axis=0)
    scale = x_train[:, 1:].std(axis=0)
    scale[scale == 0] = 1.0
    train_scaled = np.column_stack([np.ones(len(x_train)), (x_train[:, 1:] - mean) / scale])
    eval_scaled = np.column_stack([np.ones(len(x_eval)), (x_eval[:, 1:] - mean) / scale])
    weights = fit_ridge(train_scaled, y_train, alpha)
    return train_scaled @ weights, eval_scaled @ weights


def tree_fit(x, y, max_depth=8, min_leaf=2):
    """A small CART regression tree implemented for teaching (squared error)."""
    def build(indices, depth):
        target = y[indices]
        node = {"value": float(target.mean()), "feature": None, "threshold": None}
        if depth >= max_depth or len(indices) < 2 * min_leaf or np.all(target == target[0]):
            return node
        best_loss = float("inf")
        best = None
        for feature in range(1, x.shape[1]):
            order = indices[np.argsort(x[indices, feature])]
            sorted_x = x[order, feature]
            for split in range(min_leaf, len(order) - min_leaf + 1):
                if sorted_x[split-1] == sorted_x[split]:
                    continue
                left_idx, right_idx = order[:split], order[split:]
                left_y, right_y = y[left_idx], y[right_idx]
                loss = ((left_y-left_y.mean())**2).sum() + ((right_y-right_y.mean())**2).sum()
                if loss < best_loss:
                    best_loss = loss
                    threshold = (sorted_x[split-1] + sorted_x[split]) / 2
                    best = (feature, float(threshold), left_idx, right_idx)
        if best is None:
            return node
        feature, threshold, left_idx, right_idx = best
        node.update({"feature": feature, "threshold": threshold,
                     "left": build(left_idx, depth+1), "right": build(right_idx, depth+1)})
        return node
    return build(np.arange(len(y)), 0)


def tree_predict(tree, x):
    result = []
    for row in x:
        node = tree
        while node["feature"] is not None:
            node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        result.append(node["value"])
    return np.asarray(result)


def mae(actual, predicted):
    return float(np.mean(np.abs(actual - predicted)))


def fit_predict(model, x_train, y_train, x_eval):
    if model == "A":
        return ridge_predict(x_train, y_train, x_eval, alpha=0.0)
    if model == "B":
        tree = tree_fit(x_train, y_train, max_depth=8, min_leaf=2)
        return tree_predict(tree, x_train), tree_predict(tree, x_eval)
    return ridge_predict(x_train, y_train, x_eval, alpha=5.0)


def classify(train_error, test_error, train_baseline, test_baseline):
    """Pattern label; this rule is a guide, not a statistical test."""
    gap = test_error - train_error
    # A failed chronological holdout can reflect time drift, not overfitting.
    if test_error > 1.2 * test_baseline:
        return "Test loses to persistence; inspect time shift / seasonality"
    if gap > max(1.0, 0.35 * test_error):
        return "Possible high variance / generalization gap"
    if train_error >= 0.8 * train_baseline and test_error >= 0.8 * test_baseline:
        return "Possible high bias / weak signal"
    return "More balanced pattern; inspect slices"


def write_curve_svg(path, curves):
    width, height, left, top, plot_w, plot_h = 980, 560, 85, 85, 800, 350
    all_values = [v for group in curves.values() for vals in group.values() for v in vals]
    max_error = max(1.0, max(all_values) * 1.12)
    def point(i, value):
        return left + i * plot_w / 3, top + plot_h - value / max_error * plot_h
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="85" y="38" font-family="Arial" font-size="22" font-weight="bold" fill="#142B4A">Real-data learning curves</text>',
           '<text x="85" y="62" font-family="Arial" font-size="13" fill="#536273">Chronological holdout; training samples increase</text>',
           f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#8797a4"/>',
           f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#8797a4"/>',
           f'<text x="20" y="{top+plot_h/2}" transform="rotate(-90 20 {top+plot_h/2})" font-family="Arial" font-size="14" fill="#536273">MAE (units)</text>',
           f'<text x="{left+plot_w/2-130}" y="{top+plot_h+45}" font-family="Arial" font-size="14" fill="#536273">Training data fraction</text>']
    fractions = [30, 50, 70, 100]
    for i, fraction in enumerate(fractions):
        x, _ = point(i, 0)
        svg.append(f'<text x="{x-14:.1f}" y="{top+plot_h+22}" font-family="Arial" font-size="12" fill="#536273">{fraction}%</text>')
    palette = {"A": "#D49A22", "B": "#C84D4D", "C": "#23816F"}
    for model, group in curves.items():
        for kind, color in (("train", "#087E8B"), ("validation", palette[model])):
            points = " ".join(f"{x:.1f},{y:.1f}" for x, y in [point(i, v) for i, v in enumerate(group[kind])])
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        x, y = point(3, group["validation"][-1])
        svg.append(f'<text x="{x-8:.1f}" y="{y-8:.1f}" font-family="Arial" font-size="13" font-weight="bold" fill="{palette[model]}">{model}</text>')
    svg += ['<line x1="260" y1="530" x2="292" y2="530" stroke="#087E8B" stroke-width="3"/>',
            '<text x="300" y="535" font-family="Arial" font-size="13" fill="#536273">Training MAE</text>',
            '<line x1="455" y1="530" x2="487" y2="530" stroke="#D49A22" stroke-width="3"/>',
            '<text x="495" y="535" font-family="Arial" font-size="13" fill="#536273">Validation MAE (model colors)</text>', '</svg>']
    path.write_text("\n".join(svg), encoding="utf-8")


def main():
    if not DATA_FILE.exists():
        print("Dataset not found. First run: python3 download_data.py")
        sys.exit(1)
    code, description, total_units, weekly, cleaning = load_top_product_weekly_demand(DATA_FILE)
    weeks = [week for week, _ in weekly]
    values = np.asarray([quantity for _, quantity in weekly], dtype=float)
    if len(values) < 20:
        raise ValueError("Not enough weekly history to run this demonstration safely.")

    targets = np.arange(4, len(values))
    y = values[targets]
    features = make_features(values, targets)
    split = int(len(targets) * 0.8)
    train_idx, test_idx = targets[:split], targets[split:]
    y_train, y_test = y[:split], y[split:]

    # Persistence baseline: next week's demand equals the latest observed week.
    base_train = values[train_idx - 1]
    base_test = values[test_idx - 1]
    train_base_mae, test_base_mae = mae(y_train, base_train), mae(y_test, base_test)

    results = []
    curves = {}
    for model in ("A", "B", "C"):
        x_train_all = features[model][:split]
        x_test = features[model][split:]
        train_pred, test_pred = fit_predict(model, x_train_all, y_train, x_test)
        train_error, test_error = mae(y_train, train_pred), mae(y_test, test_pred)
        diagnosis = classify(train_error, test_error, train_base_mae, test_base_mae)
        results.append({
            "Model": model,
            "Model_Type": {"A": "Trend-only linear regression", "B": "Deep CART regression tree", "C": "Regularized lag and seasonal ridge"}[model],
            "Train_MAE_units": round(train_error, 3),
            "Test_MAE_units": round(test_error, 3),
            "Train_Test_Gap": round(test_error - train_error, 3),
            "Persistence_Test_MAE": round(test_base_mae, 3),
            "Pattern_Diagnosis": diagnosis,
        })
        train_curve, valid_curve = [], []
        for fraction in (0.30, 0.50, 0.70, 1.00):
            n = max(5, int(len(y_train) * fraction))
            xs, ys = x_train_all[:n], y_train[:n]
            fit_train, fit_valid = fit_predict(model, xs, ys, x_test)
            train_curve.append(mae(ys, fit_train))
            valid_curve.append(mae(y_test, fit_valid))
        curves[model] = {"train": train_curve, "validation": valid_curve}

    results_csv = ROOT / "08_real_data_results.csv"
    with results_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader(); writer.writerows(results)
    curve_file = ROOT / "09_real_data_learning_curves.svg"
    write_curve_svg(curve_file, curves)

    summary = [
        "CASE STUDY 39 — REAL DATA DEMONSTRATION",
        f"Dataset: UCI Online Retail; selected StockCode {code} — {description}",
        f"Selected item total positive units: {total_units:,.0f}",
        f"Date span: {weeks[0]} to {weeks[-1]} ({len(weekly)} weekly buckets)",
        f"Chronological split: {len(train_idx)} training targets, {len(test_idx)} test targets",
        f"Positive transaction rows included: {cleaning['valid_positive_sale_rows']:,}",
        f"Cancellation rows skipped: {cleaning['cancelled_invoice_rows_skipped']:,}",
        f"Nonpositive quantity rows skipped: {cleaning['nonpositive_quantity_rows_skipped']:,}",
        f"Persistence baseline train MAE: {train_base_mae:.3f}; test MAE: {test_base_mae:.3f} units",
        f"Mean weekly demand: train={float(np.mean(y_train)):.1f}; test={float(np.mean(y_test)):.1f} units",
        "",
        "Model metrics (MAE in units; smaller is better):",
    ]
    for row in results:
        summary.append(f"Model {row['Model']} ({row['Model_Type']}): train={row['Train_MAE_units']}, test={row['Test_MAE_units']}, gap={row['Train_Test_Gap']}; {row['Pattern_Diagnosis']}")
    summary += [
        "",
        "Scope and limitations:",
        "- This is a public historical UK retailer dataset, not the assignment team's private data.",
        "- We selected the product with the widest number of active weeks; ties use total positive quantity. Cancellations and nonpositive quantities are excluded.",
        "- Missing product-weeks are filled with zero sales; this can confuse no-sales weeks with stockouts.",
        "- The data spans about one year; seasonal conclusions are limited.",
        "- A and C use ridge regression; B is a small teaching CART tree. The diagnosis label is a heuristic, not a statistical test.",
        "- If a model loses to the last-week persistence baseline, the code flags possible time shift/seasonality before calling the gap overfitting.",
        "- One-step-ahead test predictions use the immediately previous observed weeks as lags.",
        "- The assignment's stipulated A/B/C patterns remain illustrative assumptions; these real-data metrics are a separate reproducible demonstration.",
        "",
        f"Full row-level source: {DATA_FILE.relative_to(ROOT)}",
        "Dataset source: UCI Machine Learning Repository, Online Retail (doi:10.24432/C5BW33)",
    ]
    summary_file = ROOT / "10_real_data_summary.txt"
    summary_file.write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print(f"\nCreated: {results_csv.name}, {curve_file.name}, {summary_file.name}")


if __name__ == "__main__":
    main()
