# Next-week volatility forecasting for BIST100

Forecasts the five-day Parkinson volatility of XU100 with an MLP and an LSTM, compared with
Random Forest, SVR, linear HAR, GARCH(1,1) and persistence.

## Run

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python run_experiment.py     # about 9 minutes on an 8-core CPU

The frozen data used for the reported results is in `data/`. `download_data.py` fetches it again
from Yahoo Finance and overwrites those files; Yahoo can revise history, so numbers may differ.

## Outputs (`results/`)

Metric tables (validation, test, calibrated), Diebold-Mariano tests, regime and bias tables,
ablations, walk-forward QLIKE, test predictions and two figures.

Target and metric definitions are in the header of `run_experiment.py`.

`python make_figure.py` draws the figure below from the saved test predictions.

## Test results (Nov 2022 – Dec 2025, 780 days)

| Model | QLIKE | RMSE |
|---|---|---|
| LSTM | 0.252 | 0.00501 |
| MLP | 0.258 | 0.00499 |
| HAR (linear) | 0.260 | 0.00499 |
| SVR | 0.263 | 0.00500 |
| Random Forest | 0.275 | 0.00509 |
| GARCH(1,1) | 0.297 | 0.00675 |
| Persistence | 0.332 | 0.00589 |

The LSTM is not significantly better than the MLP, HAR, SVR or Random Forest (Diebold-Mariano on QLIKE, p >= 0.10).

![Test period forecasts](results/test_forecasts.png)
