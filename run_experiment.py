"""Next-week (t+1..t+5) volatility forecasting for BIST100.

Definitions used everywhere:
  daily Parkinson variance   v_t = ln(High_t / Low_t)^2 / (4 ln 2)
  five-day variance          RV_t = mean(v_{t+1}, ..., v_{t+5})     (per day, not annualised)
  five-day volatility        sigma_t = sqrt(RV_t)
  model target               y_t = ln(sigma_t)
  variance forecast          h_t = exp(2 * y_hat_t)
  QLIKE                      mean(RV/h - ln(RV/h) - 1)              (computed on variances)
RMSE, MAE and R2 are computed on volatility (sigma).

Run:  python download_data.py   (once)
      python run_experiment.py
"""
import copy
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from arch import arch_model
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch import nn

warnings.filterwarnings("ignore")
torch.set_num_threads(4)

WINDOW, HORIZON, GAP = 22, 5, 5
SEEDS = range(10)
FEATURES = ["log_ret", "abs_ret", "log_park", "dlog_vol"]


# ---------------------------------------------------------------- data
def load_data():
    d = pd.read_csv("data/xu100_raw.csv", index_col=0, parse_dates=True).sort_index()
    log = {"raw_rows": len(d)}
    d = d[~d.index.duplicated()].dropna(subset=["High", "Low", "Close", "Volume"])
    valid = (d.Volume > 0) & (d.High > d.Low) & (d.Low > 0)
    log["removed_zero_volume_or_invalid"] = int((~valid).sum())
    d = d[valid].copy()

    # Yahoo reports volume in units 100x smaller from 2020-07-27 onwards.
    volume = d.Volume.astype(float).copy()
    volume[volume.index < "2020-07-27"] /= 100.0
    # Isolated unit errors: >10x away from the median of the PREVIOUS 40 days (no look-ahead).
    trailing = volume.rolling(40, min_periods=10).median().shift(1)
    bad = (np.log10(volume / trailing).abs() > 1).fillna(False)
    log["volume_glitches_masked"] = [str(x.date()) for x in d.index[bad]]
    volume[bad] = np.nan

    d["log_ret"] = np.log(d.Close).diff()
    d["abs_ret"] = d.log_ret.abs()
    d["park_var"] = np.log(d.High / d.Low) ** 2 / (4 * np.log(2))
    d["log_park"] = 0.5 * np.log(d.park_var)
    d["dlog_vol"] = np.log(volume).diff().fillna(0.0)  # change next to a masked value = 0

    fx = pd.read_csv("data/usdtry_raw.csv", index_col=0, parse_dates=True).sort_index()
    close = fx.Close[~fx.index.duplicated()].reindex(d.index, method="ffill")
    # Lagged one day: the FX daily bar can close after the Istanbul stock market.
    d["usdtry_ret"] = np.log(close).diff().shift(1)

    d = d.iloc[2:]
    log["clean_rows"] = len(d)
    return d, log


def make_samples(d, columns):
    X = d[columns].to_numpy(np.float32)
    v = d.park_var.to_numpy()
    seq, har, rv, last5, dates, end = [], [], [], [], [], []
    for t in range(WINDOW - 1, len(d) - HORIZON):
        seq.append(X[t - WINDOW + 1 : t + 1])
        har.append([0.5 * np.log(v[t - k + 1 : t + 1].mean()) for k in (1, 5, 22)])
        rv.append(v[t + 1 : t + 1 + HORIZON].mean())
        last5.append(v[t - 4 : t + 1].mean())
        dates.append(d.index[t])
        end.append(d.index[t + HORIZON])
    s = dict(seq=np.stack(seq), har=np.array(har, np.float32), rv=np.array(rv),
             last5=np.array(last5), dates=pd.DatetimeIndex(dates), target_end=pd.DatetimeIndex(end))
    s["y"] = (0.5 * np.log(s["rv"])).astype(np.float32)
    s["flat"] = np.hstack([s["seq"].reshape(len(rv), -1), s["har"]])
    return s


def split_indices(n):
    a, b = int(n * 0.70), int(n * 0.85)
    return np.arange(0, a), np.arange(a + GAP, b), np.arange(b + GAP, n)


# ---------------------------------------------------------------- scaling (training data only)
def scale(s, tr):
    n, w, f = s["seq"].shape
    seq_sc = StandardScaler().fit(s["seq"][tr].reshape(-1, f))
    seq = seq_sc.transform(s["seq"].reshape(-1, f)).reshape(n, w, f).astype(np.float32)
    flat = StandardScaler().fit(s["flat"][tr]).transform(s["flat"]).astype(np.float32)
    mu, sd = s["y"][tr].mean(), s["y"][tr].std()
    return seq, flat, ((s["y"] - mu) / sd).astype(np.float32), mu, sd


# ---------------------------------------------------------------- neural nets
class MLP(nn.Module):
    def __init__(self, n_in, hidden=(64, 32)):
        super().__init__()
        layers = []
        for h in hidden:
            layers += [nn.Linear(n_in, h), nn.ReLU(), nn.Dropout(0.2)]
            n_in = h
        self.net = nn.Sequential(*layers, nn.Linear(n_in, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class LSTM(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 64, batch_first=True)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1]).squeeze(-1)


def train_net(build, X, z, tr, va, seed, max_epochs=300, patience=20):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, z = torch.from_numpy(X), torch.from_numpy(z)
    model = build()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    best, best_state, wait, history = np.inf, None, 0, []
    for _ in range(max_epochs):
        model.train()
        order = rng.permutation(tr)  # shuffles minibatches inside the training period only
        total = 0.0
        for i in range(0, len(order), 64):
            idx = torch.from_numpy(order[i : i + 64])
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), z[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(X[va]), z[va]).item()
        history.append((total / len(order), val))
        if val < best - 1e-5:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(X).numpy(), history


def net_forecasts(s, tr, va, kind, seeds, hidden=(64, 32), drop_har=False):
    seq, flat, z, mu, sd = scale(s, tr)
    if drop_har:
        flat = flat[:, :-3]
    if kind == "lstm":
        X, build = seq, lambda: LSTM(seq.shape[2])
    else:
        X, build = flat, lambda: MLP(flat.shape[1], hidden)
    out = [train_net(build, X, z, tr, va, k) for k in seeds]
    return np.stack([p * sd + mu for p, _ in out]), out[0][1]


# ---------------------------------------------------------------- conventional models
def rf_forecast(s, tr, seed=0):
    rf = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1)
    return rf.fit(s["flat"][tr], s["y"][tr]).predict(s["flat"])


def tune_svr(s, tr, va):
    _, flat, z, mu, sd = scale(s, tr)
    best = None
    for C in (0.1, 0.3, 1, 3, 10):
        for gamma in (0.0003, 0.001, 0.003, 0.01, 0.03):
            for eps in (0.05, 0.1, 0.3):
                m = SVR(C=C, gamma=gamma, epsilon=eps).fit(flat[tr], z[tr])
                mse = np.mean((m.predict(flat[va]) - z[va]) ** 2)
                if best is None or mse < best[0]:
                    best = (mse, dict(C=C, gamma=gamma, epsilon=eps))
    return best[1]


def svr_forecast(s, tr, params):
    _, flat, z, mu, sd = scale(s, tr)
    return SVR(**params).fit(flat[tr], z[tr]).predict(flat) * sd + mu


def garch_forecast(d, s, tr):
    """GARCH(1,1) parameters estimated on training returns only, then filtered forward."""
    r = d.log_ret * 100
    fit = arch_model(r[: s["dates"][tr[-1]]], mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
    mu, omega, alpha, beta = fit.params[["mu", "omega", "alpha[1]", "beta[1]"]]
    e2 = ((r - mu) ** 2).to_numpy()
    var = np.empty(len(r))
    var[0] = e2[: s["dates"][tr].size].mean()
    for t in range(1, len(r)):
        var[t] = omega + alpha * e2[t - 1] + beta * var[t - 1]
    nxt = omega + alpha * e2 + beta * var  # variance of day t+1 known at close of t
    p, long_run = alpha + beta, omega / (1 - alpha - beta)
    avg = np.mean([long_run + p**k * (nxt - long_run) for k in range(HORIZON)], axis=0) / 1e4
    h = pd.Series(avg, index=d.index).reindex(s["dates"]).to_numpy()
    return 0.5 * np.log(h), dict(mu=mu, omega=omega, alpha=alpha, beta=beta)


# ---------------------------------------------------------------- evaluation
def qlike_series(rv, yhat):
    ratio = rv / np.exp(2 * yhat)
    return ratio - np.log(ratio) - 1


def metrics(s, idx, yhat):
    rv = s["rv"][idx]
    act, pred = np.sqrt(rv), np.exp(yhat[idx])
    err = act - pred
    return dict(QLIKE=qlike_series(rv, yhat[idx]).mean(), RMSE=np.sqrt(np.mean(err**2)),
                MAE=np.mean(np.abs(err)), R2=1 - np.sum(err**2) / np.sum((act - act.mean()) ** 2))


def summarise(s, idx, preds):
    """preds: name -> array (n_seeds, n_samples). Mean and std of each metric over seeds."""
    rows = {}
    for name, p in preds.items():
        m = pd.DataFrame([metrics(s, idx, yhat) for yhat in p])
        row = m.mean().to_dict()
        if len(p) > 1:
            row.update({f"{k}_std": v for k, v in m.std().items()})
        rows[name] = row
    return pd.DataFrame(rows).T


def calibration_shift(s, va, yhat):
    """QLIKE-optimal variance scale estimated on validation, returned as a shift of log-volatility."""
    return 0.5 * np.log(np.mean(s["rv"][va] / np.exp(2 * yhat[va])))


def diebold_mariano(loss_a, loss_b, lag=10):
    """Newey-West (Bartlett) variance because five-day targets overlap, plus small-sample correction.
    Negative statistic: model A has the lower loss."""
    d = loss_a - loss_b
    n, dc = len(d), d - d.mean()
    lrv = dc @ dc / n + 2 * sum((1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n for k in range(1, lag + 1))
    stat = d.mean() / np.sqrt(lrv / n)
    stat *= np.sqrt((n + 1 - 2 * HORIZON + HORIZON * (HORIZON - 1) / n) / n)
    return float(stat), float(2 * stats.t.sf(abs(stat), n - 1))


def mean_loss(s, idx, p, kind):
    if kind == "qlike":
        return np.mean([qlike_series(s["rv"][idx], y[idx]) for y in p], axis=0)
    return np.mean([(np.sqrt(s["rv"][idx]) - np.exp(y[idx])) ** 2 for y in p], axis=0)


# ---------------------------------------------------------------- experiments
def walk_forward(d, s, svr_params, years):
    """Refit at the start of each year on all earlier data; hyper-parameters stay fixed."""
    n = len(s["y"])
    out = {}
    for year in years:
        test = np.where(s["dates"].year == year)[0]
        past = np.where(s["target_end"] < s["dates"][test[0]])[0]
        cut = int(len(past) * 0.9)
        tr, va = past[:cut], past[cut + GAP :]
        preds = {
            "Persistence": [0.5 * np.log(s["last5"])],
            "GARCH(1,1)": [garch_forecast(d, s, past)[0]],
            "HAR (linear)": [LinearRegression().fit(s["har"][past], s["y"][past]).predict(s["har"])],
            "SVR": [svr_forecast(s, past, svr_params)],
            "Random Forest": [rf_forecast(s, past)],
            "MLP": net_forecasts(s, tr, va, "mlp", range(5))[0],
            "LSTM": net_forecasts(s, tr, va, "lstm", range(5))[0],
        }
        for name, p in preds.items():
            out.setdefault(name, {})[year] = np.mean([metrics(s, test, y)["QLIKE"] for y in p])
        print("walk-forward", year, "done", flush=True)
    assert n == len(s["y"])
    return pd.DataFrame(out).T


def main():
    d, info = load_data()
    s = make_samples(d, FEATURES)
    tr, va, te = split_indices(len(s["y"]))
    for name, idx in (("train", tr), ("validation", va), ("test", te)):
        info[name] = dict(n=len(idx), first=str(s["dates"][idx[0]].date()), last=str(s["dates"][idx[-1]].date()))
    assert s["target_end"][tr[-1]] < s["dates"][va[0]] and s["target_end"][va[-1]] < s["dates"][te[0]]
    print(json.dumps(info, indent=1), flush=True)

    preds, history = {}, {}
    preds["Persistence"] = np.stack([0.5 * np.log(s["last5"])])
    g, info["garch_params"] = garch_forecast(d, s, tr)
    preds["GARCH(1,1)"] = np.stack([g])
    preds["HAR (linear)"] = np.stack([LinearRegression().fit(s["har"][tr], s["y"][tr]).predict(s["har"])])
    info["svr_params"] = tune_svr(s, tr, va)
    preds["SVR"] = np.stack([svr_forecast(s, tr, info["svr_params"])])
    preds["Random Forest"] = np.stack([rf_forecast(s, tr, k) for k in SEEDS])
    preds["MLP"], history["MLP"] = net_forecasts(s, tr, va, "mlp", SEEDS)
    preds["LSTM"], history["LSTM"] = net_forecasts(s, tr, va, "lstm", SEEDS)
    preds["MLP shallow (32)"], _ = net_forecasts(s, tr, va, "mlp", SEEDS, hidden=(32,))

    val_table = summarise(s, va, preds)
    test_table = summarise(s, te, preds)
    calibrated = {n: np.stack([y + calibration_shift(s, va, y) for y in p]) for n, p in preds.items()}
    cal_table = summarise(s, te, calibrated)

    dm = []
    for a, b in [("LSTM", "MLP"), ("LSTM", "HAR (linear)"), ("LSTM", "Random Forest"), ("LSTM", "SVR"),
                 ("LSTM", "GARCH(1,1)"), ("MLP", "HAR (linear)"), ("MLP", "Random Forest"), ("MLP", "SVR"),
                 ("MLP", "GARCH(1,1)"), ("MLP", "Persistence"), ("LSTM", "Persistence")]:
        for kind in ("qlike", "se"):
            la, lb = mean_loss(s, te, preds[a], kind), mean_loss(s, te, preds[b], kind)
            stat, p = diebold_mariano(la, lb)
            _, p_long = diebold_mariano(la, lb, lag=22)
            dm.append(dict(A=a, B=b, loss=kind, DM=stat, p=p, p_lag22=p_long))
    dm = pd.DataFrame(dm)

    # High volatility: actual sigma above the 80th percentile of the TRAINING period, and the test-period top 10%.
    sig = np.sqrt(s["rv"])
    regimes = {"calm": te[sig[te] <= np.quantile(sig[tr], 0.8)], "high": te[sig[te] > np.quantile(sig[tr], 0.8)],
               "top10pct_test": te[sig[te] > np.quantile(sig[te], 0.9)]}
    info["regime_n"] = {k: len(v) for k, v in regimes.items()}
    regime_table = pd.concat({k: summarise(s, v, preds)[["QLIKE", "RMSE"]] for k, v in regimes.items()}, axis=1)
    bias_table = pd.DataFrame({n: {k: float(np.mean([np.exp(y[v]).mean() - sig[v].mean() for y in p]))
                                   for k, v in regimes.items()} for n, p in preds.items()}).T

    # Ablations (LSTM and MLP), same samples and splits.
    ablation = {}
    for label, cols in (("base", FEATURES), ("no volume", FEATURES[:3]), ("+ USD/TRY", FEATURES + ["usdtry_ret"])):
        sa = make_samples(d, cols)
        for kind in ("mlp", "lstm"):
            p = preds[kind.upper()] if label == "base" else net_forecasts(sa, tr, va, kind, SEEDS)[0]
            ablation[f"{kind.upper()} {label}"] = p
    ablation["MLP without HAR features"], _ = net_forecasts(s, tr, va, "mlp", SEEDS, drop_har=True)
    ablation_val = summarise(s, va, ablation)
    ablation_test = summarise(s, te, ablation)

    years = sorted(set(s["dates"][te].year) - {s["dates"][te[0]].year})
    wf = walk_forward(d, s, info["svr_params"], years)

    tables = dict(validation=val_table, test=test_table, test_calibrated=cal_table, dm=dm, regimes=regime_table,
                  bias=bias_table, ablation_validation=ablation_val, ablation_test=ablation_test, walk_forward_qlike=wf)
    for name, t in tables.items():
        t.to_csv(f"results/{name}.csv")
        print(f"\n== {name} ==\n{t.to_string(float_format=lambda x: f'{x:.5f}')}")
    json.dump(info, open("results/run_info.json", "w"), indent=2, default=float)
    pd.DataFrame({"date": s["dates"][te], "actual": sig[te],
                  **{n: np.exp(p[:, te]).mean(0) for n, p in preds.items()}}).to_csv(
        "results/test_predictions.csv", index=False)

    # Figures
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(s["dates"][te], sig[te], color="black", lw=1, label="Actual (Parkinson, next 5 days)")
    for n in ("LSTM", "MLP", "GARCH(1,1)"):
        ax.plot(s["dates"][te], np.exp(preds[n][:, te]).mean(0), lw=0.9, label=n)
    ax.set_ylabel("Daily volatility")
    ax.set_title("Test period: predicted vs actual")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/predictions.png", dpi=180)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, (n, h) in zip(axes, history.items()):
        ax.plot([a for a, _ in h], label="train")
        ax.plot([b for _, b in h], label="validation")
        ax.set_title(f"{n} (seed 0)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE (standardised log-vol)")
        ax.legend()
    fig.tight_layout()
    fig.savefig("results/loss_curves.png", dpi=180)


if __name__ == "__main__":
    main()
