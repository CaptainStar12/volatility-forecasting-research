"""
Pre-registered signal tests.

1. Kalman filter on the gold-silver spread, log(GLD / SLV): a fitted version and a
   fixed-smoothness oscillator traded as mean reversion.
2. An information-coefficient (IC) screen with HAC t-statistics at 1-120 day horizons.
3. Phase-coherence measures across five ETFs, and single-asset phase coherence and
   return-volume mutual information, tested against future returns and volatility.

All tests use a 2015-01-01 train/test split and only data available on each day.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm


# ---------------------------------------------------------------------------
# Data loading and shared helpers
# ---------------------------------------------------------------------------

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

def scorecard(r, name):
    """Prints annualized return, volatility, Sharpe ratio and max drawdown for daily log returns."""
    ann_ret = r.mean() * 252                              # annualizes the average daily return
    ann_vol = r.std() * np.sqrt(252)                      # annualizes daily volatility
    sharpe = ann_ret / ann_vol                            # computes the Sharpe ratio (no risk-free rate)

    wealth = np.exp(r.cumsum())                           # turns log returns into a growth-of-$1 path
    drawdown = wealth / wealth.cummax() - 1               # measures the drop from each running peak
    max_dd = drawdown.min()                               # finds the worst drawdown

    print(f"{name}: return {ann_ret:.1%} vol {ann_vol:.1%} Sharpe {sharpe:.2f} max drawdown {max_dd:.1%}")

def ic_check(signal, target, rows, horizons=[1, 5, 20, 60, 120]):
    """Prints the IC and HAC t-statistic of a signal against future changes in a target."""
    for h in horizons:
        fwd = target.shift(-(h + 1)) - target.shift(-1)      # measures the change from tomorrow over the next h days (matches the 1-day delay)
        d = pd.DataFrame({"s": signal, "f": fwd})[rows].dropna()
        ic = d["s"].corr(d["f"])                              # computes the information coefficient
        r = smf.ols("f ~ s", data=d).fit(cov_type="HAC", cov_kwds={"maxlags": max(h, 5)})   # corrects the t-stat for overlapping windows
        print(f"h={h:>3}  IC={ic:+.3f}  t={r.tvalues['s']:+.2f}  n={len(d)}")


# ---------------------------------------------------------------------------
# Test 1: Kalman filter on the gold-silver spread
# ---------------------------------------------------------------------------

gld = load("GLD")
slv = load("SLV")

pair = pd.DataFrame({"gld":np.log(gld["adjClose"]), "slv":np.log(slv["adjClose"])}).dropna()   # aligns both by date and keeps shared days

pair["spread"] = pair["gld"] - pair["slv"]             # computes the log gold-to-silver ratio

print(pair.head())
print(pair.index[0])                                   # checks the pair starts when SLV launched (2006)

cutoff = pd.Timestamp('2015-01-01 00:00:00', tz='UTC')

train = pair[pair.index < cutoff]                      # keeps pre-2015 rows for fitting

# Fitted version: lets the data choose the filter's smoothness
kf_model = sm.tsa.UnobservedComponents(train["spread"], level="local level")
kf_model_results = kf_model.fit(disp=False)            # estimates noise settings on training data only

kf_full = sm.tsa.UnobservedComponents(pair["spread"], level="local level")
kf_full_results = kf_full.filter(kf_model_results.params)   # runs the filter over all dates with the trained settings

kf_level = pd.Series(kf_full_results.filtered_state[0], index=pair.index)

print(kf_model_results.params)                         # shows R and Q; Q much larger than R means the level tracks the spread


# Fixed-smoothness Kalman: gain about 0.095, like a 20-day moving average
fixed = np.array([1.0, 0.01])                          # sets R = 1 and Q = 0.01; only the ratio matters
kf_fixed = kf_full.filter(fixed)                       # runs the filter with our chosen smoothness, no fitting
level = pd.Series(kf_fixed.filtered_state[0], index=pair.index)

# Oscillator: distance from the level, in units of normal daily movement
pair["dev"] = pair["spread"] - level
pair["scale"] = pair["spread"].diff().rolling(22).std()   # measures typical daily spread change (the ATR idea)
pair["osc"] = pair["dev"] / pair["scale"]

# Mean-reversion rule
pair["raw_pos"] = 0
pair.loc[pair["osc"] > 1, "raw_pos"] = -1              # shorts the spread when it's stretched high
pair.loc[pair["osc"] < -1, "raw_pos"] = 1              # buys the spread when it's stretched low

# Returns
pair["spread_ret"] = pair["spread"].diff()             # equals GLD return minus SLV return
pair["next_ret"] = pair["spread_ret"].shift(-1)

COST = 0.0004                                          # charges 2 bps per leg, two legs

def run_pair(rows, name):
    """Backtests the spread rule over the given rows with a one-day delay and costs."""
    pos = pair["raw_pos"].shift(1).loc[rows]           # uses yesterday's signal (1-day delay)
    gross = pos * pair["next_ret"].loc[rows]
    net = gross - pos.diff().abs().fillna(0) * COST
    scorecard(net.dropna(), name)

print(pair["osc"].describe())                          # checks the oscillator actually varies
print("Share of days in a trade:", (pair["raw_pos"] != 0).mean())

run_pair(pair.index < cutoff, "Train 2006-2014")
run_pair(pair.index >= cutoff, "Test 2015-2026")

# Quick IC and cost diagnostics for the test period
test = pair.index >= cutoff
for h in [1, 5, 20]:
    fwd = pair["spread"].shift(-h) - pair["spread"]                 # measures the spread's change over the next h days
    ic = pair["osc"][test].corr(fwd[test])                          # checks whether the oscillator lines up with it
    print(f"IC, {h}-day horizon: {ic:.3f}")

pos = pair["raw_pos"].shift(1)[test]
gross = (pos * pair["next_ret"][test]).dropna()
scorecard(gross, "Test gross (before costs)")          # shows the result before trading costs
print("Position changes per year:", pos.diff().abs().mean() * 252)   # measures how often the rule trades

# ---------------------------------------------------------------------------
# Test 2: IC gatekeeper on the oscillator
# ---------------------------------------------------------------------------

print("Oscillator vs spread, train:")
ic_check(pair["osc"], pair["spread"], pair.index < cutoff)
print("Oscillator vs spread, test:")
ic_check(pair["osc"], pair["spread"], pair.index >= cutoff)


# ---------------------------------------------------------------------------
# Test 3: cross-asset phase-coherence measures
# ---------------------------------------------------------------------------

from scipy.signal import hilbert, detrend

tickers = ["SPY", "QQQ", "IWM", "TLT", "GLD"]
px = pd.DataFrame({t: np.log(load(t)["adjClose"]) for t in tickers}).dropna()   # aligns all five; starts when GLD does (2004)

def causal_phase(x, W=64):
    """Returns each day's cycle phase, using only the past W days."""
    out = np.full(len(x), np.nan)
    v = x.values
    for t in range(W, len(v)):
        seg = detrend(v[t - W + 1 : t + 1])            # removes the trend from the last 64 days only
        out[t] = np.angle(hilbert(seg))[-1]            # reads today's cycle phase, using no future data
    return pd.Series(out, index=x.index)

phase = pd.DataFrame({t: causal_phase(px[t]) for t in tickers})

pairs = [(a, b) for i, a in enumerate(tickers) for b in tickers[i + 1:]]   # lists all 10 asset pairs
sq = pd.concat([((phase[a] - phase[b] + np.pi) % (2 * np.pi) - np.pi) ** 2 for a, b in pairs], axis=1)   # wraps each phase gap into -pi..pi and squares it
dve = 1 - sq.mean(axis=1) / np.pi ** 2                 # computes alignment: 1 = in sync, 0 = scattered
xiah = dve.rolling(22).std()                           # measures how unstable the alignment is
idp = dve.rolling(22).mean() / (xiah + 1e-6)           # rewards strong, stable alignment

spy = px["SPY"]
spy_vol = spy.diff().abs().cumsum()                    # running total of absolute returns, so its forward change = future volatility

train_rows = px.index < cutoff
test_rows = px.index >= cutoff

for name, sig in [("DVE", dve), ("XIAH", xiah), ("IDP", idp)]:
    for tname, tgt in [("returns", spy), ("volatility", spy_vol)]:
        print(f"\n{name} vs SPY {tname}, train:")
        ic_check(sig, tgt, train_rows)
        print(f"{name} vs SPY {tname}, test:")
        ic_check(sig, tgt, test_rows)

# Pre-registered check: does IDP predict SPY volatility beyond current volatility?
reg = pd.DataFrame({
    "fvol": spy_vol.shift(-6) - spy_vol.shift(-1),        # sums SPY's absolute returns over the next 5 days (after the 1-day delay)
    "idp": idp,
    "rv_m": spy.diff().abs().rolling(22).mean(),           # measures current 22-day volatility
})

for name, rows in [("Train", train_rows), ("Test", test_rows)]:
    d = reg[rows].dropna()
    base = smf.ols("fvol ~ rv_m", data=d).fit(cov_type="HAC", cov_kwds={"maxlags": 5})        # fits current volatility alone
    full = smf.ols("fvol ~ idp + rv_m", data=d).fit(cov_type="HAC", cov_kwds={"maxlags": 5})  # adds IDP on top
    print(f"{name}: IDP t={full.tvalues['idp']:+.2f}  rv_m t={full.tvalues['rv_m']:+.2f}  "
          f"R2 without IDP={base.rsquared:.3f}  with IDP={full.rsquared:.3f}  n={len(d)}")


# ---------------------------------------------------------------------------
# Test 4: single-asset phase coherence and return-volume mutual information
# (stricter |t| > 3 bar to account for multiple testing)
# ---------------------------------------------------------------------------

def ic_ts(signal, target, rows, horizons=[1, 5, 20, 60, 120]):
    """Returns the HAC t-statistic of a signal against future target changes at each horizon."""
    ts = []
    for h in horizons:
        fwd = target.shift(-(h + 1)) - target.shift(-1)
        d = pd.DataFrame({"s": signal, "f": fwd})[rows].dropna()
        r = smf.ols("f ~ s", data=d).fit(cov_type="HAC", cov_kwds={"maxlags": max(h, 5)})
        ts.append(r.tvalues["s"])
    return np.array(ts)                                   # returns the t-stat at each horizon

def passes(t_tr, t_te, bar=3):
    """Applies the pass rule: |t| > bar at 2+ horizons, same sign, in both periods."""
    for sign in [1, -1]:                                  # checks both directions, requiring the same sign in both periods
        if (sign * t_tr > bar).sum() >= 2 and (sign * t_te > bar).sum() >= 2:
            return True
    return False

def mi_binned(x, y, bins=5):
    """Estimates mutual information between two samples using rank-based bins."""
    xr = np.argsort(np.argsort(x)) * bins // len(x)       # ranks each value into 5 equal-sized bins
    yr = np.argsort(np.argsort(y)) * bins // len(y)
    joint = np.zeros((bins, bins))
    np.add.at(joint, (xr, yr), 1)                         # counts how often each pair of bins occurs together
    p = joint / joint.sum()
    expected = p.sum(1, keepdims=True) @ p.sum(0, keepdims=True)   # computes the joint distribution if x and y were independent
    nz = p > 0
    return (p[nz] * np.log2(p[nz] / expected[nz])).sum()  # computes mutual information in bits

def rolling_ec(ret, relv, W=64):
    """Computes squared mutual information between returns and relative volume over a rolling window."""
    out = np.full(len(ret), np.nan)
    r, v = ret.values, relv.values
    for t in range(W, len(r)):
        a, b = r[t - W + 1 : t + 1], v[t - W + 1 : t + 1]
        if np.isnan(a).any() or np.isnan(b).any():
            continue                                      # skips windows with missing data
        out[t] = mi_binned(a, b) ** 2                     # squares MI, per EC = I^2 / B with B = 1
    return pd.Series(out, index=ret.index)

def single_dve(lp):
    """Measures phase alignment across 16-, 32- and 64-day cycles of one price series."""
    ph = pd.DataFrame({W: causal_phase(lp, W) for W in [16, 32, 64]})   # reads phases at three cycle lengths
    pairs = [(16, 32), (16, 64), (32, 64)]
    sq = pd.concat([((ph[a] - ph[b] + np.pi) % (2 * np.pi) - np.pi) ** 2 for a, b in pairs], axis=1)
    return 1 - sq.mean(axis=1) / np.pi ** 2

for t in tickers:
    df_t = load(t)
    lp = np.log(df_t["adjClose"])
    ret = lp.diff()
    cumvol = ret.abs().cumsum()                           # its forward change gives future volatility
    logv = np.log(df_t["adjVolume"].replace(0, np.nan))
    relv = logv - logv.rolling(22).mean()                 # measures volume relative to its recent normal
    sigs = {"DVE_single": single_dve(lp), "EC": rolling_ec(ret, relv)}
    tr, te = lp.index < cutoff, lp.index >= cutoff

    for sname, s in sigs.items():
        for tname, tgt in [("returns", lp), ("volatility", cumvol)]:
            t_tr, t_te = ic_ts(s, tgt, tr), ic_ts(s, tgt, te)
            ok = passes(t_tr, t_te)
            print(f"{t:4} {sname:10} {tname:10} train t={np.round(t_tr, 1)}  test t={np.round(t_te, 1)}  {'PASS' if ok else 'fail'}")

            if ok and tname == "volatility":              # runs the control check only for volatility passes
                reg = pd.DataFrame({"fvol": cumvol.shift(-6) - cumvol.shift(-1), "s": s,
                                    "rv_m": ret.abs().rolling(22).mean()})
                for pn, rows in [("train", tr), ("test", te)]:
                    d = reg[rows].dropna()
                    r = smf.ols("fvol ~ s + rv_m", data=d).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
                    print(f"      control {pn}: signal t={r.tvalues['s']:+.2f}")
