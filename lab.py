"""Data, forecasts, optimizer and backtest for the placebo-controlled portfolio audit."""
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neural_network import MLPRegressor

DATA = Path(__file__).parent / "data"
MODELS = {
    "ridge": lambda: Ridge(alpha=10.0),
    "elastic_net": lambda: ElasticNet(alpha=0.001, l1_ratio=0.5),
    "random_forest": lambda: RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=50, random_state=0, n_jobs=-1),
    "gradient_boost": lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=150,
                                                            min_samples_leaf=100, random_state=0),
    "neural_net": lambda: MLPRegressor(hidden_layer_sizes=(16, 8), alpha=1.0, max_iter=500, random_state=0),
}
ML = list(MODELS)
FORECASTS = ["hist_mean", "momentum", *ML]
GAMMA, KAPPA, IC_SCALE, MARKET = 5.0, 0.0025, 0.05, 0.01


# ---------------------------------------------------------------- data
def load():
    px = pd.read_parquet(DATA / "prices.parquet")
    close = px.pivot(index="date", columns="sid", values="close")
    value = px.pivot(index="date", columns="sid", values="turnover")
    mem = pd.read_csv(DATA / "membership.csv", parse_dates=["date"])
    rf = pd.read_csv(DATA / "rate_index.csv", parse_dates=["date"]).set_index("date").close
    bench = pd.read_csv(DATA / "benchmark.csv", parse_dates=["date"]).set_index("date").close
    return close, value, mem, rf, bench


def calendar(days, start="2015-01-01"):
    """Month-end signal dates and the next-day trade dates."""
    last = pd.Series(days, index=days).groupby(days.to_period("M")).max()
    last = last[last >= start]
    pos = days.get_indexer(last)
    keep = pos + 1 < len(days)
    keep &= last.index < days[-1].to_period("M")  # the current month is incomplete
    return days[pos[keep]], days[pos[keep] + 1]


def features_at(close, value, t):
    """Features from data up to and including day t."""
    c = close.iloc[max(0, t - 252): t + 1]
    r = c.pct_change(fill_method=None)
    v = value.iloc[max(0, t - 252): t + 1]
    mkt = r.mean(axis=1)
    beta = r.sub(r.mean()).mul(mkt - mkt.mean(), axis=0).mean() / mkt.var()
    last = c.iloc[-1]
    return pd.DataFrame({
        "rev_1m": last / c.iloc[-22] - 1,
        "mom_6_1": c.iloc[-22] / c.iloc[-127] - 1,
        "mom_12_1": c.iloc[-22] / c.iloc[0] - 1,
        "vol_3m": r.iloc[-63:].std(),
        "vol_12m": r.std(),
        "beta": beta,
        "liquidity": np.log(v.iloc[-63:].mean()),
        "amihud": (r.abs() / v).iloc[-63:].mean(),
        "value_trend": v.iloc[-21:].mean() / v.mean(),
        "max_day": r.iloc[-21:].max(),
    })


def build_panel(close, value, mem, start="2015-01-01"):
    """One dict per month with everything known at the signal date, plus the holding-period return."""
    days = close.index
    sig, trade = calendar(days, start)
    sids = close.columns
    filled = close.ffill()  # a delisted stock keeps its last price until sold
    snap = {d.to_period("M"): g for d, g in mem.groupby("date")}
    panel = []
    for k, (s, e) in enumerate(zip(sig, trade)):
        g = snap[s.to_period("M")]
        t = days.get_loc(s)
        hist = close.iloc[max(0, t - 251): t + 1]
        ok = [x for x in g.sid if hist[x].count() >= 126 and not np.isnan(filled.at[s, x])]
        idx = sids.get_indexer(ok)
        daily = close.iloc[t - 252: t + 1, idx].pct_change(fill_method=None).iloc[1:]
        daily = daily.T.fillna(daily.mean(axis=1)).T.to_numpy()
        feats = features_at(close, value, t).loc[ok]
        x = (feats.rank(pct=True) * 2 - 1).fillna(0.0)
        month = {
            "signal": s, "trade": e, "idx": idx,
            "sector": g.set_index("sid").sector.loc[ok].to_numpy(),
            "x": x.to_numpy(),
            "mom": feats.mom_12_1.fillna(feats.mom_12_1.median()).to_numpy(),
            "mean": np.nan_to_num(np.nanmean(daily, axis=0)),
            "vol": daily.std(axis=0) * np.sqrt(21),
            "cov_sample": np.cov(daily, rowvar=False) * 21,
            "cov_lw": LedoitWolf().fit(daily).covariance_ * 21,
        }
        if k + 1 < len(trade):
            ret = (filled.loc[trade[k + 1]] / filled.loc[e] - 1).fillna(0.0).to_numpy()
            month["ret_all"], month["ret"], month["end"] = ret, ret[idx], trade[k + 1]
            month["y"] = pd.Series(month["ret"]).rank(pct=True).to_numpy() * 2 - 1
        panel.append(month)
    return panel


# ---------------------------------------------------------------- forecasts
def zscore(a):
    a = np.asarray(a, float)
    s = a.std()
    return (a - a.mean()) / s if s > 1e-12 else np.zeros_like(a)


def train_months(panel, k):
    """Months whose holding period had ended by signal date k."""
    return [j for j in range(k) if "end" in panel[j] and panel[j]["end"] <= panel[k]["signal"]]


def forecasts(panel, first_test, refit_every=12):
    """z-scored forecast per test month for every model."""
    test = [k for k in range(first_test, len(panel)) if "ret" in panel[k]]
    out = {m: [] for m in FORECASTS}
    fitted = {}
    for n, k in enumerate(test):
        if n % refit_every == 0:
            tr = train_months(panel, k)
            X = np.vstack([panel[j]["x"] for j in tr])
            y = np.concatenate([panel[j]["y"] for j in tr])
            fitted = {m: make().fit(X, y) for m, make in MODELS.items()}
        out["hist_mean"].append(zscore(panel[k]["mean"]))
        out["momentum"].append(zscore(panel[k]["mom"]))
        for m in ML:
            out[m].append(zscore(fitted[m].predict(panel[k]["x"])))
    return test, out


# ---------------------------------------------------------------- optimizer
@njit(cache=True)
def _prox(v, w0, thr, cap, out):
    """argmin .5|w-v|^2 + thr|w-w0|_1 with sum(w)=1 and 0<=w<=cap, by bisection on the budget multiplier."""
    lo, hi = v.min() - cap - thr - 1.0, v.max() + thr + 1.0
    for _ in range(60):
        tau = 0.5 * (lo + hi)
        total = 0.0
        for i in range(v.size):
            d = v[i] - tau - w0[i]
            d = d - thr if d > thr else (d + thr if d < -thr else 0.0)
            out[i] = min(max(w0[i] + d, 0.0), cap)
            total += out[i]
        if abs(total - 1.0) < 1e-10:
            break
        if total > 1.0:
            lo = tau
        else:
            hi = tau


@njit(cache=True)
def solve(cov, mu, gamma, kappa, w0, cap, start, lmax):
    """FISTA for: min gamma/2 w'Cw - mu'w + kappa|w-w0|, long only, fully invested, capped."""
    step = 1.0 / (gamma * lmax)
    w, z, new = start.copy(), start.copy(), np.empty_like(start)
    t = 1.0
    for it in range(3000):
        grad = gamma * (cov @ z) - mu
        _prox(z - step * grad, w0, step * kappa, cap, new)
        diff = np.abs(new - w).max()
        if np.dot(z - new, new - w) > 0:  # restart momentum when it overshoots
            t = 1.0
        t_next = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        z = new + (t - 1) / t_next * (new - w)
        w[:] = new
        t = t_next
        if diff < 2e-6 and it > 5:
            break
    return w


@njit(parallel=True, cache=True)
def solve_batch(cov, mu, w0, cap, lmax, kind):
    """One portfolio per row. kind: 0 min variance, 1 max Sharpe, 2 mean-variance, 3 with turnover penalty."""
    out = np.empty_like(mu)
    n = mu.shape[1]
    for b in prange(mu.shape[0]):
        equal = np.full(n, 1.0 / n)
        if kind == 0:
            out[b] = solve(cov, np.zeros(n), 1.0, 0.0, equal, cap, equal, lmax)
        elif kind == 1:
            w, gamma = equal, GAMMA
            for _ in range(20):
                w = solve(cov, mu[b], gamma, 0.0, equal, cap, w, lmax)
                g = max(np.dot(mu[b], w) / np.dot(w, cov @ w), 1e-3)
                done = abs(g - gamma) < 1e-3 * gamma
                gamma = g
                if done:
                    break
            out[b] = w
        else:
            kappa = KAPPA if kind == 3 else 0.0
            # no penalty on the first trade out of cash
            prev = w0[b] if w0[b].sum() > 0 else equal
            out[b] = solve(cov, mu[b], GAMMA, kappa if w0[b].sum() > 0 else 0.0, prev, cap, equal, lmax)
    return out


ALLOCATORS = {"min_var": 0, "max_sharpe": 1, "mean_var": 2, "mv_turnover": 3}


# ---------------------------------------------------------------- backtest
def backtest(panel, test, z, allocator, cov="cov_lw", cap=0.10, keep_weights=False):
    """z: list over test months of (B, n_members) z-scores. Returns gross returns and value traded, (B, T)."""
    B = 1 if allocator in ("equal", "min_var") else z[0].shape[0]
    N = panel[0]["ret_all"].size
    held = np.zeros((B, N))  # drifted weights over all securities
    gross, traded, weights = np.empty((B, len(test))), np.empty((B, len(test))), []
    for n, k in enumerate(test):
        m = panel[k]
        idx, C = m["idx"], np.ascontiguousarray(m[cov])
        if allocator == "equal":
            w = np.full((1, idx.size), 1.0 / idx.size)
        else:
            alpha = np.zeros((B, idx.size)) if z is None else IC_SCALE * m["vol"] * np.atleast_2d(z[n])
            mu = np.ascontiguousarray(MARKET + alpha)
            lmax = float(np.linalg.eigvalsh(C)[-1])
            w = solve_batch(C, mu, np.ascontiguousarray(held[:, idx]), cap, lmax, ALLOCATORS[allocator])
        full = np.zeros((B, N))
        full[:, idx] = w
        traded[:, n] = np.abs(full - held).sum(axis=1)
        gross[:, n] = full @ m["ret_all"]
        held = full * (1 + m["ret_all"]) / (1 + gross[:, n])[:, None]
        weights.append(w)
    return (gross, traded, weights) if keep_weights else (gross, traded)


# ---------------------------------------------------------------- placebo
def pairings(panel, test, seed, within_sector=False):
    """Per month, donor[i] = member whose forecast member i receives. Pairs persist while both stay."""
    rng = np.random.default_rng(seed)
    pair, out = {}, []
    for k in test:
        m = panel[k]
        ids = m["idx"]
        group = dict(zip(ids, m["sector"] if within_sector else [0] * len(ids)))
        pair = {r: d for r, d in pair.items() if r in group and d in group and group[r] == group[d]}
        used = set(pair.values())
        for g in sorted(set(group.values())):
            need = [i for i in ids if group[i] == g and i not in pair]
            free = [i for i in ids if group[i] == g and i not in used]
            pair.update(zip(need, rng.permutation(free)))
        pos = {i: p for p, i in enumerate(ids)}
        out.append(np.array([pos[pair[i]] for i in ids]))
    return out


def placebo_z(z, pairs):
    """z: list over months of (n,). pairs: list over runs of pairings. -> list of (B, n)."""
    return [np.stack([z[n][p[n]] for p in pairs]) for n in range(len(z))]


def p_value(real, null):
    return (1 + np.sum(null >= real)) / (1 + null.size)


# ---------------------------------------------------------------- metrics
def sharpe(net, rf):
    x = net - rf
    return x.mean(axis=-1) / x.std(axis=-1, ddof=1) * np.sqrt(12)


def metrics(gross, traded, rf, cost):
    net = gross - cost * traded
    x = net - rf
    wealth = np.cumprod(1 + net)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    down = np.sqrt(np.mean(np.minimum(x, 0) ** 2))
    return {
        "ann_return": wealth[-1] ** (12 / net.size) - 1,
        "ann_vol": net.std(ddof=1) * np.sqrt(12),
        "sharpe": sharpe(net, rf),
        "sortino": x.mean() / down * np.sqrt(12),
        "max_drawdown": (wealth / peak - 1).min(),
        "turnover_monthly": traded[1:].mean() / 2,
        "cost_drag_annual": cost * traded.mean() * 12,
    }
