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
