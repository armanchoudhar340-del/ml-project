"""Case Study 39: simple, runnable bias–variance demonstration.

This file uses tiny hand-made examples because the case study supplied no dataset.
It calculates illustrative MAE values and draws illustrative learning curves.
It does NOT train the company's three real forecasting models.
Run with: python3 05_demo_code.py
Only the Python standard library is needed.
"""
from pathlib import Path
import csv

FOLDER = Path(__file__).resolve().parent

# Four toy observations. The absolute forecast mistakes are chosen to match
# the assignment's example pattern: A=18, B=2, C=10 on training data.
train_actual = [100, 120, 90, 140]
train_forecasts = {
    "A": [82, 138, 72, 158],   # each absolute mistake is 18
    "B": [98, 122, 88, 142],   # each absolute mistake is 2
    "C": [90, 130, 80, 150],   # each absolute mistake is 10
}

test_actual = [110, 105, 130, 125]
test_forecasts = {
    "A": [90, 125, 110, 145],  # each absolute mistake is 20
    "B": [86, 129, 106, 149], # each absolute mistake is 24
    "C": [98, 117, 118, 137], # each absolute mistake is 12
}

FIRST_ACTION = {
    "A": "Check target and features; add useful signal gradually",
    "B": "Check leakage and split; regularize or simplify",
    "C": "Keep as benchmark; inspect segment residuals",
}


def mae(actual, predicted):
    """Mean Absolute Error = average of the absolute mistakes."""
    mistakes = [abs(a - p) for a, p in zip(actual, predicted)]
    return sum(mistakes) / len(mistakes)


def diagnose(train_error, test_error):
    """A tiny rule-of-thumb matching the three patterns in this case."""
    gap = test_error - train_error
    if train_error >= 15 and gap < 5:
        return "High bias / underfit"
    if gap >= 10:
        return "High variance / overfit"
    return "Balanced candidate"


# Calculate and print the example table.
results = []
for model in ("A", "B", "C"):
    train_mae = mae(train_actual, train_forecasts[model])
    test_mae = mae(test_actual, test_forecasts[model])
    results.append({
        "Model": model,
        "Training_MAE_Illustrative": round(train_mae, 2),
        "Test_MAE_Illustrative": round(test_mae, 2),
        "Train_Test_Gap": round(test_mae - train_mae, 2),
        "Diagnosis": diagnose(train_mae, test_mae),
        "First_Action": FIRST_ACTION[model],
    })

csv_path = FOLDER / "04_Model_Error_Table.csv"
with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("ILLUSTRATIVE RESULTS (MAE in demand units)")
print("Model | Train MAE | Test MAE | Gap | Diagnosis")
for row in results:
    print(f"{row['Model']:>5} | {row['Training_MAE_Illustrative']:>9.2f} | "
          f"{row['Test_MAE_Illustrative']:>8.2f} | {row['Train_Test_Gap']:>4.2f} | "
          f"{row['Diagnosis']}")
print(f"\nUpdated table: {csv_path.name}")

# The learning-curve coordinates are also illustrative sketches. Each list
# shows errors at 20%, 40%, 60%, 80%, and 100% of the assumed training rows.
curve_data = {
    "A": {"train": [23, 21, 20, 19, 18], "validation": [25, 23, 22, 21, 20]},
    "B": {"train": [8, 5, 3, 2.5, 2], "validation": [32, 29, 27, 25, 24]},
    "C": {"train": [16, 14, 12, 11, 10], "validation": [20, 17, 15, 13, 12]},
}

# Draw an SVG using plain text. A browser can open this file; no chart package needed.
WIDTH, HEIGHT = 980, 540
LEFT, TOP, PLOT_W, PLOT_H = 90, 75, 790, 340
MAX_ERROR = 35

def point(index, value):
    x = LEFT + index * PLOT_W / 4
    y = TOP + PLOT_H - value / MAX_ERROR * PLOT_H
    return x, y

colors = {"A": "#D49A22", "B": "#C84D4D", "C": "#23816F"}
svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
    '<rect width="100%" height="100%" fill="#ffffff"/>',
    '<text x="90" y="35" font-family="Arial" font-size="22" font-weight="bold" fill="#142B4A">Illustrative learning curves</text>',
    '<text x="90" y="58" font-family="Arial" font-size="13" fill="#536273">Lower MAE is better • Values are sketches, not measured results</text>',
]
# Axes and labels
svg += [
    f'<line x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{TOP+PLOT_H}" stroke="#9aa9b5"/>',
    f'<line x1="{LEFT}" y1="{TOP+PLOT_H}" x2="{LEFT+PLOT_W}" y2="{TOP+PLOT_H}" stroke="#9aa9b5"/>',
    f'<text x="20" y="{TOP+PLOT_H/2}" transform="rotate(-90 20 {TOP+PLOT_H/2})" font-family="Arial" font-size="14" fill="#536273">MAE (units)</text>',
    f'<text x="{LEFT+PLOT_W/2-90}" y="{TOP+PLOT_H+55}" font-family="Arial" font-size="14" fill="#536273">Training rows increase →</text>',
]
for tick in (0, 10, 20, 30):
    y = TOP + PLOT_H - tick / MAX_ERROR * PLOT_H
    svg.append(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{LEFT+PLOT_W}" y2="{y:.1f}" stroke="#e1e7eb"/>')
    svg.append(f'<text x="{LEFT-32}" y="{y+5:.1f}" font-family="Arial" font-size="12" fill="#536273">{tick}</text>')
for i, percent in enumerate((20, 40, 60, 80, 100)):
    x = LEFT + i * PLOT_W / 4
    svg.append(f'<text x="{x-14:.1f}" y="{TOP+PLOT_H+22}" font-family="Arial" font-size="12" fill="#536273">{percent}%</text>')

# Each model gets a pair of lines: teal for training and gold for validation.
for model, values in curve_data.items():
    for kind, color in (("train", "#087E8B"), ("validation", "#E3A23B")):
        coords = [point(i, value) for i, value in enumerate(values[kind])]
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
    label_y = 105 + (ord(model) - ord("A")) * 28
    svg.append(f'<text x="700" y="{label_y}" font-family="Arial" font-size="15" font-weight="bold" fill="{colors[model]}">Model {model}</text>')

svg += [
    '<line x1="170" y1="495" x2="200" y2="495" stroke="#087E8B" stroke-width="3"/>',
    '<text x="207" y="500" font-family="Arial" font-size="13" fill="#536273">Training MAE</text>',
    '<line x1="350" y1="495" x2="380" y2="495" stroke="#E3A23B" stroke-width="3"/>',
    '<text x="387" y="500" font-family="Arial" font-size="13" fill="#536273">Validation MAE</text>',
    '</svg>',
]
svg_path = FOLDER / "06_Illustrative_Learning_Curves.svg"
svg_path.write_text("\n".join(svg), encoding="utf-8")
print(f"Learning-curve sketch: {svg_path.name}")
print("Remember: replace these example numbers with measured results when a real dataset is available.")
