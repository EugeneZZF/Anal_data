from pathlib import Path
import warnings

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

matplotlib.use("Agg")
warnings.simplefilter("ignore", np.exceptions.RankWarning)

import matplotlib.pyplot as plt


base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "sales_sku_06.csv")

sales = df["sales"].values

print("Продажи:", sales)

P = 1000
C = 300
m = P - C

k = 5

coef_s1 = 0.15 + 0.05 * (k % 3)
coef_s2 = 0.10 + 0.05 * (k % 3)
coef_s3 = 1.3 + 0.1 * (k % 3)


naive_forecast = sales[-1]


t = np.arange(1, len(sales) + 1)
coeffs = np.polyfit(t, sales, 1)
trend_forecast = coeffs[0] * (len(sales) + 1) + coeffs[1]


alpha = 0.3
ses = [sales[0]]

for i in range(1, len(sales)):
    ses.append(alpha * sales[i - 1] + (1 - alpha) * ses[i - 1])

ses_forecast = alpha * sales[-1] + (1 - alpha) * ses[-1]

naive_preds = sales[:-1]
naive_actuals = sales[1:]
mae_naive = mean_absolute_error(naive_actuals, naive_preds)

trend_preds = []
trend_actuals = []

for i in range(2, len(sales) + 1):
    x = np.arange(1, i)
    y = sales[: i - 1]
    coef = np.polyfit(x, y, 1)
    pred = coef[0] * i + coef[1]
    trend_preds.append(pred)
    trend_actuals.append(sales[i - 1])

mae_trend = mean_absolute_error(trend_actuals, trend_preds)

ses_preds = ses[:-1]
ses_actuals = sales[1:]
mae_ses = mean_absolute_error(ses_actuals, ses_preds)

print("MAE мпрогнозов:")
print(f"Наивный: {mae_naive:.2f}")
print(f"Тренд: {mae_trend:.2f}")
print(f"SES: {mae_ses:.2f}")

mae_values = {
    "Наивный": mae_naive,
    "Тренд": mae_trend,
    "SES": mae_ses,
}

best_method = min(mae_values, key=mae_values.get)
print(f"\nЛучший метод: {best_method}")

if best_method == "Наивный":
    D0 = int(round(naive_forecast))
elif best_method == "Тренд":
    D0 = int(round(trend_forecast))
else:
    D0 = int(round(ses_forecast))

print(f"Базовый прогноз D0 = {D0}")

r0 = df["returns"].sum() / df["sales"].sum()

D1 = int(round(D0 * (1 + coef_s1)))
D2 = int(round(D0 * (1 - coef_s2)))
D3 = D0

r = r0 * coef_s3

scenarios = ["S0 (база)", "S1 (рост)", "S2 (падение)", "S3 (возвраты)"]
demands = [D0, D1, D2, D3]

profits = []
for d in demands:
    profit = d * m * (1 - r)
    profits.append(profit)

worst_idx = np.argmin(profits)

print(f"\nХудший сценарий: {scenarios[worst_idx]}")
print(f"Прибыль: {profits[worst_idx]:,.0f} руб.")

plt.figure()
plt.plot(sales, label="Продажи")
plt.axhline(D0, linestyle="--", label="Прогноз")
plt.legend()
plt.title("Продажи и прогноз")

plot_path = base_dir / "laba_2_plot.png"
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.close()

print(f"График сохранен: {plot_path}")
