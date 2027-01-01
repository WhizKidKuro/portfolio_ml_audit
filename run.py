"""Run every experiment and write results/. Usage: python run.py [--quick]"""
import sys

import numpy as np
import pandas as pd
from arch.bootstrap import SPA
from scipy.stats import kurtosis, norm, skew, spearmanr

import lab

QUICK = "--quick" in sys.argv
B, DRAWS, B_CONTROL = (20, 3, 20) if QUICK else (1000, 40, 200)
COSTS = [0, 10, 25, 50, 100]
COST = 0.0025
OUT = lab.Path(__file__).parent / ("results_quick" if QUICK else "results")
ALLOC = ["mv_turnover", "max_sharpe", "mean_var"]
TESTED = ["momentum", *lab.ML]


def shapley_variance(grid, factors, value="sharpe"):
    """Split the variance of `value` over a full factorial among the factors (Shapley on explained variance)."""
    from itertools import combinations
    from math import factorial

    def explained(s):
        return grid.groupby(list(s))[value].transform("mean").var(ddof=0) if s else 0.0

    p, out = len(factors), {}
    for f in factors:
        rest = [g for g in factors if g != f]
        out[f] = sum(factorial(r) * factorial(p - r - 1) / factorial(p) * (explained((*s, f)) - explained(s))
                     for r in range(p) for s in combinations(rest, r))
    return pd.Series(out) / grid[value].var(ddof=0)


def block_bootstrap_diff(a, b, rf, reps=5000, block=6, seed=0):
    """95% interval for Sharpe(a) - Sharpe(b), paired circular blocks."""
    rng = np.random.default_rng(seed)
    n = a.size
    starts = rng.integers(0, n, (reps, n // block + 1))
    i = ((starts[..., None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    d = lab.sharpe(a[i], rf[i]) - lab.sharpe(b[i], rf[i])
    return np.percentile(d, [2.5, 97.5])


def deflated_sharpe(x, trials_monthly_sr):
    n, k = x.size, trials_monthly_sr.size
    sr = x.mean() / x.std(ddof=1)
    e = 0.5772156649
    sr0 = trials_monthly_sr.std(ddof=1) * ((1 - e) * norm.ppf(1 - 1 / k) + e * norm.ppf(1 - 1 / (k * np.e)))
    den = np.sqrt(1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) / 4 * sr**2)
    return norm.cdf((sr - sr0) * np.sqrt(n - 1) / den)


def holm(p):
    order = np.argsort(p)
    adj = np.maximum.accumulate(np.asarray(p)[order] * np.arange(len(p), 0, -1))
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    close, value, mem, rate, bench = lab.load()
    panel = lab.build_panel(close, value, mem)
    first = next(k for k, m in enumerate(panel) if m["signal"] >= pd.Timestamp("2017-12-01"))
    test, z = lab.forecasts(panel, first)
    start = [panel[k]["trade"] for k in test]
    end = [panel[k]["end"] for k in test]
    rf = (rate.reindex(end, method="ffill").to_numpy() / rate.reindex(start, method="ffill").to_numpy()) - 1
    index_ret = bench.reindex(end, method="ffill").to_numpy() / bench.reindex(start, method="ffill").to_numpy() - 1
    print(f"test: {len(test)} months, {start[0].date()} to {end[-1].date()}", flush=True)

    # ---- every configuration once (full factorial) plus forecast-free baselines
    runs, grid = {}, []
    for cov in ["cov_sample", "cov_lw"]:
        for cap in [0.05, 0.10]:
            runs[("-", cov, "min_var", cap)] = lab.backtest(panel, test, None, "min_var", cov, cap)
            for f in lab.FORECASTS:
                zf = [a[None, :] for a in z[f]]
                for a in ALLOC:
                    g, t = lab.backtest(panel, test, zf, a, cov, cap)
                    runs[(f, cov, a, cap)] = (g, t)
                    grid.append(dict(forecast=f, risk_model=cov, allocator=a, cap=cap,
                                     sharpe=lab.sharpe(g[0] - COST * t[0], rf)))
    grid = pd.DataFrame(grid)
    grid.to_csv(OUT / "grid.csv", index=False)
    shapley_variance(grid, ["forecast", "risk_model", "allocator", "cap"]).rename("share").to_csv(OUT / "decomposition.csv")
    ew = lab.backtest(panel, test, None, "equal")

    # ---- headline table, cost sensitivity, monthly returns (Ledoit-Wolf, 10% cap)
    strategies = {"Nifty 100 index (price)": (index_ret, np.zeros(len(test))),
                  "equal_weight": (ew[0][0], ew[1][0])}
    g, t = runs[("-", "cov_lw", "min_var", 0.10)]
    strategies["min_variance"] = (g[0], t[0])
    for a in ALLOC:
        for f in lab.FORECASTS:
            g, t = runs[(f, "cov_lw", a, 0.10)]
            strategies[f"{f}|{a}"] = (g[0], t[0])
    perf = pd.DataFrame({k: lab.metrics(g, t, rf, 0.0 if k.startswith("Nifty") else COST)
                         for k, (g, t) in strategies.items()}).T
    perf.index.name = "strategy"
    perf.to_csv(OUT / "performance.csv")
    pd.DataFrame([dict(strategy=k, cost_bps=c, **lab.metrics(g, t, rf, c / 1e4))
                  for k, (g, t) in strategies.items() if not k.startswith("Nifty") for c in COSTS]
                 ).to_csv(OUT / "cost_sensitivity.csv", index=False)
    net = pd.DataFrame({k: g - (0 if k.startswith("Nifty") else COST) * t for k, (g, t) in strategies.items()},
                       index=pd.Index(end, name="date"))
    net["risk_free"] = rf
    net.to_csv(OUT / "monthly_returns.csv")

    eg, et = ew[0][0], ew[1][0]
    be = []
    for k, (g, t) in strategies.items():
        if k.startswith("Nifty") or k == "equal_weight":
            continue
        dg, dt = g.mean() - eg.mean(), t.mean() - et.mean()
        be.append(dict(strategy=k, breakeven_bps=max(dg / dt, 0) * 1e4 if dt > 0 else (np.inf if dg > 0 else 0)))
    pd.DataFrame(be).to_csv(OUT / "breakeven.csv", index=False)

    # ---- forecast accuracy
    acc = []
    for f in lab.FORECASTS:
        ic = np.array([spearmanr(z[f][n], panel[k]["ret"]).statistic for n, k in enumerate(test)])
        ic = np.nan_to_num(ic)
        acc.append(dict(model=f, mean_ic=ic.mean(), ic_tstat=ic.mean() / ic.std(ddof=1) * np.sqrt(ic.size),
                        net_sharpe=perf.loc[f"{f}|mv_turnover", "sharpe"]))
    pd.DataFrame(acc).to_csv(OUT / "accuracy.csv", index=False)

    # ---- placebo tests
    rows, nulls = [], {}
    for kind, sector in [("all", False), ("within_sector", True)]:
        pairs = [lab.pairings(panel, test, seed, sector) for seed in range(B)]
        for f in TESTED:
            zp = lab.placebo_z(z[f], pairs)
            for a in ALLOC:
                g, t = lab.backtest(panel, test, zp, a)
                null = lab.sharpe(g - COST * t, rf)
                real = perf.loc[f"{f}|{a}", "sharpe"]
                nulls[f"{kind}|{f}|{a}"] = null
                rows.append(dict(placebo=kind, model=f, allocator=a, real_sharpe=real, null_median=np.median(null),
                                 null_p95=np.percentile(null, 95), p_value=lab.p_value(real, null),
                                 real_turnover=perf.loc[f"{f}|{a}", "turnover_monthly"],
                                 null_turnover=t[:, 1:].mean() / 2))
            print("placebo", kind, f, flush=True)
    res = pd.DataFrame(rows)
    res["p_holm"] = np.nan
    for _, idx in res[res.model.isin(lab.ML)].groupby(["placebo", "allocator"]).groups.items():
        res.loc[idx, "p_holm"] = holm(res.loc[idx, "p_value"].to_numpy())
    res.to_csv(OUT / "placebo.csv", index=False)
    np.savez_compressed(OUT / "placebo_nulls.npz", **nulls)

    # ---- positive control: can the test see a skill of known size?
    control = []
    pairs = [lab.pairings(panel, test, 10_000 + s) for s in range(B_CONTROL)]
    for ic in [0.0, 0.02, 0.05, 0.10]:
        hits, realised = [], []
        for d in range(DRAWS):
            rng = np.random.default_rng(d)
            e = rng.standard_normal(close.shape[1])
            zs = []
            for k in test:
                m = panel[k]
                e = 0.8 * e + 0.6 * rng.standard_normal(e.size)  # persistent noise, like a real model
                zs.append(lab.zscore(ic * lab.zscore(m["y"]) + np.sqrt(1 - ic**2) * e[m["idx"]]))
            g, t = lab.backtest(panel, test, [a[None, :] for a in zs], "mv_turnover")
            real = lab.sharpe(g[0] - COST * t[0], rf)
            g, t = lab.backtest(panel, test, lab.placebo_z(zs, pairs), "mv_turnover")
            hits.append(lab.p_value(real, lab.sharpe(g - COST * t, rf)) <= 0.05)
            realised.append(np.mean([spearmanr(a, panel[k]["ret"]).statistic for a, k in zip(zs, test)]))
        control.append(dict(true_ic=ic, realised_ic=np.mean(realised), detection_rate=np.mean(hits), draws=DRAWS))
        print("control", control[-1], flush=True)
    pd.DataFrame(control).to_csv(OUT / "positive_control.csv", index=False)

    # ---- tests against the simple benchmarks
    rows = []
    for f in lab.ML:
        a = net[f"{f}|mv_turnover"].to_numpy()
        for base in ["equal_weight", "min_variance"]:
            lo, hi = block_bootstrap_diff(a, net[base].to_numpy(), rf)
            rows.append(dict(model=f, versus=base, sharpe_diff=lab.sharpe(a, rf) - lab.sharpe(net[base].to_numpy(), rf),
                             ci_low=lo, ci_high=hi))
    pd.DataFrame(rows).to_csv(OUT / "benchmark_tests.csv", index=False)
    summary = {}
    for base in ["equal_weight", "min_variance"]:
        spa = SPA(-net[base].to_numpy(), -net[[f"{f}|mv_turnover" for f in lab.ML]].to_numpy(),
                  block_size=6, reps=5000, seed=0)
        spa.compute()
        summary[f"spa_p_vs_{base}"] = float(spa.pvalues["consistent"])
    trials = np.array([(g[0] - COST * t[0] - rf).mean() / (g[0] - COST * t[0] - rf).std(ddof=1) for g, t in runs.values()])
    best = max(runs, key=lambda k: lab.sharpe(runs[k][0][0] - COST * runs[k][1][0], rf))
    g, t = runs[best]
    summary.update(trials=len(trials), best_config=" / ".join(map(str, best)),
                   best_sharpe=float(lab.sharpe(g[0] - COST * t[0], rf)),
                   best_deflated_prob=float(deflated_sharpe(g[0] - COST * t[0] - rf, trials)),
                   accuracy_rank_corr=float(spearmanr([r["mean_ic"] for r in acc], [r["net_sharpe"] for r in acc]).statistic),
                   months=len(test), first=str(start[0].date()), last=str(end[-1].date()), placebo_runs=B)
    pd.Series(summary).to_json(OUT / "summary.json", indent=1)
    print(pd.Series(summary))


if __name__ == "__main__":
    main()
