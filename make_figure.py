"""Compact test-period figure (actual vs LSTM and GARCH). Run after run_experiment.py."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

d = pd.read_csv("results/test_predictions.csv", parse_dates=["date"])
plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(figsize=(4.8, 2.3))
ax.plot(d.date, d.actual, color="black", lw=0.9, label="Actual")
ax.plot(d.date, d.LSTM, color="#1f77b4", lw=0.9, label="LSTM")
ax.plot(d.date, d["GARCH(1,1)"], color="#d95f02", lw=0.7, alpha=0.8, label="GARCH(1,1)")
ax.set_ylabel("Daily volatility")
ax.legend(frameon=False, ncol=3)
ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
fig.tight_layout()
fig.savefig("results/test_forecasts.png", dpi=250)
