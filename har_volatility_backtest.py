"""
HAR volatility forecasting and volatility-targeting backtest.

Loads daily ETF data, builds close-to-close and Parkinson (high-low) volatility
measures, fits HAR models on pre-2015 data, compares forecasts out of sample
(2015-2026) with Diebold-Mariano tests, and backtests volatility targeting and
12-month momentum with a one-day execution delay and trading costs.

Change TICKER to run the same analysis on another ETF.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

TICKER = "GLD"            # selects the ETF to analyze

TARGET_VOL = 0.10         # sets the annual volatility the strategy aims for
CAP = 1.0                 # caps the position at 100% invested (no leverage)
COST = 0.0002             # charges 2 basis points per unit of position change

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def compare(actual, pred_a, pred_b):
    """Compares two forecasts by out-of-sample MSE and a Diebold-Mariano test."""
    mse_a = ((actual - pred_a)**2).mean()                 # computes the baseline forecast's mean squared error
    mse_b = ((actual - pred_b)**2).mean()                 # computes the challenger forecast's mean squared error

    print("MSE baseline:", mse_a, " MSE b:", mse_b, " improvement:", 1 - mse_b / mse_a)

    d = pd.DataFrame({"d": (actual - pred_a) ** 2 - (actual - pred_b) ** 2})   # stores the daily loss difference

    for lags in [10, 22, 44]:
        r = smf.ols("d ~ 1", data=d).fit(cov_type="HAC", cov_kwds={"maxlags":lags})   # tests whether the mean loss difference is zero
        print("lags", lags, "z =", r.tvalues["Intercept"])

def scorecard(r, name):
    """Prints annualized return, volatility, Sharpe ratio and max drawdown for daily log returns."""
    ann_ret = r.mean() * 252                              # annualizes the average daily return
    ann_vol = r.std() * np.sqrt(252)                      # annualizes daily volatility
    sharpe = ann_ret / ann_vol                            # computes the Sharpe ratio (no risk-free rate)

    wealth = np.exp(r.cumsum())                           # turns log returns into a growth-of-$1 path
    drawdown = wealth / wealth.cummax() - 1               # measures the drop from each running peak
    max_dd = drawdown.min()                               # finds the worst drawdown

    print(f"{name}: return {ann_ret:.1%} vol {ann_vol:.1%} Sharpe {sharpe:.2f} max drawdown {max_dd:.1%}")

def run(raw_pos, name):
    """Backtests any position series with a one-day delay and trading costs."""
    pos = raw_pos.shift(1)                                # uses yesterday's position (no look-ahead)
    gross = pos * next_ret                                # earns the next day's return
    net = gross - pos.diff().abs().fillna(0) * COST       # subtracts costs on each position change
    scorecard(net, name)

def backtest(forecast_ann, name):
    """Backtests volatility targeting from an annualized volatility forecast."""
    pos = (TARGET_VOL / forecast_ann).clip(upper=CAP).shift(1)   # sizes by target / forecast, capped, delayed one day

    gross = pos * next_ret                                # earns the next day's return
    net = gross - pos.diff().abs().fillna(0) * COST       # subtracts costs on each position change

    scorecard(net, name)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

FIRST_DATES = {"SPY": "1993-01-29", "QQQ": "1999-03-10", "IWM": "2000-05-26",
               "TLT": "2002-07-26", "GLD": "2004-11-18"}          # stores each ETF's first trading date


def get_client():
    """Creates a Tiingo client from the TIINGO_API_KEY environment variable."""
    from tiingo import TiingoClient                          # imports Tiingo only when a download is needed
    key = os.environ.get("TIINGO_API_KEY")                   # reads the key from an environment variable, not the code
    if not key:
        raise RuntimeError("No cached CSV and no TIINGO_API_KEY set. Set the variable to download data.")
    return TiingoClient({"session": True, "api_key": key})


def load(ticker):
    """Loads a ticker from its cached CSV, or downloads and caches it."""
    p = Path(f"{ticker}.csv")
    if p.exists():
        df = pd.read_csv(p, index_col="date", parse_dates=["date"])    # loads cached data, no key needed
    else:
        print("Downloading", ticker)
        df = get_client().get_dataframe(ticker, startDate="1993-01-29", frequency="daily")
        df.to_csv(p)                                                     # caches it for next time
    return df


df = load(TICKER)

first_date = pd.Timestamp(FIRST_DATES[TICKER], tz="UTC")                 # looks up the expected first date for this ticker

assert first_date == df.index[0], f"Expected {first_date} but got {df.index[0]} instead"   # catches wrong or truncated data

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

log_price = np.log(df['adjClose'])                     # converts adjusted prices to log prices

print(log_price.head())

df["ret"] = log_price.diff()                           # computes daily log returns

print(df["ret"].head())

df["rv"] = df["ret"].abs()                             # measures daily volatility as the absolute return

df["park"] = np.log(df["adjHigh"] / df["adjLow"]) / np.sqrt(4 * np.log(2))   # estimates daily volatility from the high-low range (Parkinson)

print(df[["rv", "park"]].describe())

df["rv_next"] = df["rv"].shift(-1)                     # stores tomorrow's volatility as the forecast target

print(df[["rv", "rv_next"]].head(3))

df["rv_w"] = df["rv"].rolling(5).mean()                # averages volatility over the past week

print(df["rv"].iloc[-5:].mean())                       # checks the rolling mean by hand
print(df["rv_w"].iloc[-1])

df["rv_m"] = df["rv"].rolling(22).mean()               # averages volatility over the past month

print(df["rv"].iloc[-22:].mean())                      # checks the rolling mean by hand
print(df["rv_m"].iloc[-1])

df["park_next"] = df["park"].shift(-1)                 # stores tomorrow's Parkinson volatility as a target
df["park_w"] = df["park"].rolling(5).mean()            # averages Parkinson volatility over the past week
df["park_m"] = df["park"].rolling(22).mean()           # averages Parkinson volatility over the past month

df["mom"] = df["ret"].rolling(252).sum()               # sums the past 12 months of log returns
df["signal"] = (df["mom"] > 0).astype(int)             # marks 1 when the 12-month return is positive, else 0

# ---------------------------------------------------------------------------
# Train/test split
# ---------------------------------------------------------------------------

har = df.dropna(subset=["rv","rv_w","rv_m","rv_next","park_next","park_w","park_m"])   # keeps rows with every HAR input
print(len(df),len(har))

cutoff = pd.Timestamp('2015-01-01 00:00:00', tz='UTC')

training_period = har[har.index < cutoff]              # keeps pre-2015 rows for fitting
testing_period = har[har.index >= cutoff]              # keeps 2015-onward rows for out-of-sample tests

assert df["mom"].loc[testing_period.index].notna().all()   # checks the momentum signal exists for every test day

print(df[["mom", "signal"]].tail())
print(df["signal"].loc[testing_period.index].mean())   # shows the share of test days the momentum signal is long

print(training_period.index[-1])                       # checks the last training date
print(testing_period.index[0])                         # checks the first test date
print(len(training_period) + len(testing_period) == len(har))   # checks no rows were lost in the split

# ---------------------------------------------------------------------------
# HAR models
# ---------------------------------------------------------------------------

har_model = smf.ols(formula='rv_next ~ rv + rv_w + rv_m', data=training_period)   # defines the classic HAR model
har_model_results = har_model.fit(cov_type="HAC", cov_kwds={"maxlags": 22})       # fits it with autocorrelation-robust errors

print(har_model_results.summary())

har_pred = har_model_results.predict(testing_period)   # forecasts volatility for the test period

print(har_pred)

a_model = smf.ols(formula='park_next ~ rv + rv_w + rv_m', data=training_period)      # predicts Parkinson volatility from close-to-close inputs
a_model_results = a_model.fit(cov_type="HAC", cov_kwds={"maxlags":22})

print(a_model_results.summary())

a_pred = a_model_results.predict(testing_period)

b_model = smf.ols(formula='park_next ~ park + park_w + park_m', data=training_period)  # predicts Parkinson volatility from Parkinson inputs
b_model_results = b_model.fit(cov_type="HAC", cov_kwds={"maxlags":22})

print(b_model_results.summary())

b_pred = b_model_results.predict(testing_period)

# ---------------------------------------------------------------------------
# Kalman filter on Parkinson volatility
# ---------------------------------------------------------------------------

kf_model = sm.tsa.UnobservedComponents(training_period["park"], level="local level")   # defines a local-level Kalman model
kf_model_results = kf_model.fit(disp=False)            # estimates its noise settings on training data only

print(kf_model_results.summary())

kf_full = sm.tsa.UnobservedComponents(har["park"], level="local level")
kf_full_results = kf_full.filter(kf_model_results.params)   # runs the filter over all dates with the trained settings

kf_level = pd.Series(kf_full_results.filtered_state[0], index=har.index)   # keeps the filtered (real-time) level

kf_pred = kf_level.loc[testing_period.index]           # uses today's filtered level as tomorrow's forecast

training_period["kf"] = kf_level.loc[training_period.index]   # adds the Kalman level as a regression input
testing_period["kf"] = kf_level.loc[testing_period.index]

print(kf_level.head())
print(kf_level.index[:3])
print(training_period["kf"].isna().sum(), len(training_period))   # checks the Kalman column has no gaps

c_model = smf.ols(formula='park_next ~ park + park_w + park_m + kf', data=training_period)   # adds the Kalman level to the Parkinson HAR
c_results = c_model.fit(cov_type="HAC", cov_kwds={"maxlags": 22})
c_pred = c_results.predict(testing_period)

d_model = smf.ols(formula='park_next ~ kf + park_w + park_m', data=training_period)   # replaces the daily input with the Kalman level
d_results = d_model.fit(cov_type="HAC", cov_kwds={"maxlags": 22})
d_pred = d_results.predict(testing_period)

# ---------------------------------------------------------------------------
# Forecast comparisons
# ---------------------------------------------------------------------------

compare(testing_period["park_next"], b_pred, d_pred)   # tests Kalman-replacing model vs Parkinson HAR

compare(testing_period["park_next"], b_pred, kf_pred)  # tests the Kalman level alone vs Parkinson HAR

mse_har = ((testing_period["rv_next"] - har_pred)**2).mean()            # computes HAR's error

print(mse_har)

mse_bench = ((testing_period["rv_next"] - testing_period["rv_m"])**2).mean()   # computes the 22-day-average benchmark's error

print(mse_bench)

improvement = 1 - (mse_har / mse_bench)                # measures HAR's improvement over the benchmark

# Diebold-Mariano test of HAR vs the 22-day average, written out step by step
dm = pd.DataFrame({"d": (testing_period["rv_next"] - testing_period["rv_m"])**2 - (testing_period["rv_next"] - har_pred)**2})

print(dm["d"].mean())                                  # checks the mean loss difference
print(mse_bench - mse_har)                             # confirms it equals the MSE gap

dm_model = smf.ols(formula='d ~ 1', data=dm)
dm_model_results = dm_model.fit(cov_type="HAC", cov_kwds={"maxlags": 22})   # tests whether the gap is significant

print(dm_model_results.summary())

compare(testing_period["park_next"], a_pred, b_pred)   # tests Parkinson inputs vs close-to-close inputs

# ---------------------------------------------------------------------------
# Volatility-targeting backtest
# ---------------------------------------------------------------------------

forecast_ann = b_pred * np.sqrt(252)                   # annualizes the Parkinson HAR forecast
print(forecast_ann.describe())

position = (TARGET_VOL / forecast_ann).clip(upper=CAP)  # sizes the position by target / forecast (same-day version)

print(position.describe())

next_ret = df["ret"].shift(-1).loc[testing_period.index]   # stores the next day's return for each test day

strat_gross = position * next_ret                      # earns the next day's return at today's position
bh_ret = next_ret                                      # stores buy-and-hold returns for comparison

print(strat_gross.describe())
print(bh_ret.describe())

costs = position.diff().abs().fillna(0) * COST         # charges costs on position changes
strat_net = strat_gross - costs

scorecard(bh_ret, "Buy-and-hold")
scorecard(strat_gross, "Vol target (gross)")
scorecard(strat_net, "Vol target (net)")

backtest(b_pred * np.sqrt(252), "Vol target, HAR (net)")       # runs the delayed HAR version

trail_ann = df["ret"].rolling(22).std().loc[testing_period.index] * np.sqrt(252)   # uses trailing 22-day volatility as a simple forecast
backtest(trail_ann, "Vol target, trailing 22d (net)")

# ---------------------------------------------------------------------------
# Momentum backtest
# ---------------------------------------------------------------------------

sig = df["signal"].loc[testing_period.index]            # keeps the momentum signal for test days only
vol_pos = (TARGET_VOL / trail_ann).clip(upper=CAP)      # sizes by trailing 22-day volatility

run(vol_pos, "Vol target only")
run(sig, "Momentum only")
run(sig * vol_pos, "Momentum x vol target")
