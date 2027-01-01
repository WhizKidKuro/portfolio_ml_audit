"""Turn results/ into report.html (self-contained). Usage: python report.py"""
import base64
import io
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import lab

ROOT = lab.Path(__file__).parent
R = ROOT / "results"
NAMES = {"hist_mean": "Historical mean", "momentum": "Momentum", "ridge": "Ridge", "elastic_net": "Elastic net",
         "random_forest": "Random forest", "gradient_boost": "Gradient boosting", "neural_net": "Neural network",
         "equal_weight": "Equal weight", "min_variance": "Minimum variance", "mv_turnover": "mean-variance + turnover penalty",
         "max_sharpe": "maximum Sharpe", "mean_var": "mean-variance", "min_var": "minimum variance",
         "cov_lw": "Ledoit-Wolf", "cov_sample": "Sample"}
BLUE, RED, GREY, GREEN = "#2563eb", "#dc2626", "#94a3b8", "#16a34a"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def name(s):
    return " · ".join(NAMES.get(p, p) for p in s.split("|"))


def fig(f, alt):
    buf = io.BytesIO()
    f.tight_layout()
    f.savefig(buf, format="png", facecolor="white")
    plt.close(f)
    return f'<figure><img alt="{alt}" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"></figure>'


def table(df, fmt):
    d = df.copy()
    for c, f in fmt.items():
        d[c] = d[c].map(lambda v: "–" if pd.isna(v) else f.format(v))
    return '<div class="scroll">' + d.to_html(index=False, border=0, escape=True) + "</div>"


def frontier():
    close, value, mem, *_ = lab.load()
    m = lab.build_panel(close, value, mem)[-1]
    C, mu, n = m["cov_lw"], m["mean"] * 21, m["idx"].size
    lmax, eq = np.linalg.eigvalsh(C)[-1], np.full(n, 1 / n)
    pts = lambda w: (np.sqrt(np.einsum("ij,jk,ik->i", w, C, w) * 12), w @ mu * 12)
    curve = np.array([lab.solve(C, mu, g, 0.0, eq, 0.10, eq, lmax) for g in np.logspace(-0.3, 3, 60)])
    rng = np.random.default_rng(0)
    cloud = rng.dirichlet(np.full(n, 0.1), 6000)
    f, ax = plt.subplots(figsize=(7, 4))
    x, y = pts(cloud)
    ax.scatter(x, y, c=y / x, s=3, cmap="viridis", alpha=0.5)
    ax.plot(*pts(curve), "k--", lw=1.2, label="Efficient frontier (10% cap)")
    best = curve[np.argmax(pts(curve)[1] / pts(curve)[0])]
    low = lab.solve(C, np.zeros(n), 1.0, 0.0, eq, 0.10, eq, lmax)
    for w, mark, col, lab_ in [(best, "^", RED, "Maximum Sharpe"), (low, "^", GREEN, "Minimum variance"), (eq, "s", BLUE, "Equal weight")]:
        ax.scatter(*pts(w[None]), marker=mark, color=col, s=70, label=lab_, zorder=3)
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annualised return (past 12 months, in sample)")
    ax.legend(frameon=False)
    return fig(f, "Efficient frontier"), m["signal"].date()


def main():
    s = json.loads((R / "summary.json").read_text())
    perf = pd.read_csv(R / "performance.csv")
    plc = pd.read_csv(R / "placebo.csv")
    net = pd.read_csv(R / "monthly_returns.csv", parse_dates=["date"])
    cost = pd.read_csv(R / "cost_sensitivity.csv")
    share = pd.read_csv(R / "decomposition.csv", index_col=0).share
    ctrl = pd.read_csv(R / "positive_control.csv")
    acc = pd.read_csv(R / "accuracy.csv")
    bt = pd.read_csv(R / "benchmark_tests.csv")
    be = pd.read_csv(R / "breakeven.csv")
    nulls = np.load(R / "placebo_nulls.npz")

    main_p = plc[(plc.placebo == "all") & (plc.allocator == "mv_turnover")].set_index("model")
    sect_p = plc[(plc.placebo == "within_sector") & (plc.allocator == "mv_turnover")].set_index("model")
    ml_p, ml_sect = main_p.loc[lab.ML], sect_p.loc[lab.ML]
    passed = [NAMES[m] for m in ml_p.index[ml_p.p_holm <= 0.05]]
    sect_passed = [NAMES[m] for m in ml_sect.index[ml_sect.p_holm <= 0.05]]
    sr = perf.set_index("strategy").sharpe
    ml_sr = pd.Series({m: sr[f"{m}|mv_turnover"] for m in lab.ML})
    bench_wins = bt[(bt.ci_low > 0)]
    f_share = share["forecast"]
    others = share.drop("forecast").sum()
    seen = ctrl[ctrl.detection_rate >= 0.8]
    floor = f"a true information coefficient of {seen.true_ic.min():.2f}" if len(seen) else "none of the tested skill levels"
    best_ml = ml_sr.idxmax()

    turn = perf.set_index("strategy").turnover_monthly
    bes = be.set_index("strategy").breakeven_bps
    keys = [f"{m}|mv_turnover" for m in lab.FORECASTS]
    h4 = spearmanr(turn[keys], bes[keys]).statistic
    spa_ok = s["spa_p_vs_equal_weight"] <= 0.05 and s["spa_p_vs_min_variance"] <= 0.05
    answer = ("At least one ML model passes the placebo test: " + ", ".join(passed) + "." if passed else
              "No ML model passes the placebo test at the 5% level after Holm correction.")
    verdicts = pd.DataFrame([
        ("H1. ML beats matched fake forecasts", "Supported: " + ", ".join(passed) if passed else "Not supported",
         f"smallest Holm p = {ml_p.p_holm.min():.3f}; within-sector placebo passes: {', '.join(sect_passed) or 'none'}"),
        ("H2. ML beats equal weight and minimum variance", "Supported" if len(bench_wins) and spa_ok else "Not supported",
         f"{len(bench_wins)} of {len(bt)} intervals exclude zero; SPA p = {s['spa_p_vs_equal_weight']:.2f} and {s['spa_p_vs_min_variance']:.2f}"),
        ("H3. Design choices matter more than the model", "Supported" if others > f_share else "Not supported",
         f"forecast explains {f_share:.0%} of net Sharpe variance, other choices {others:.0%}"),
        ("H4. Costs hit high-turnover models first", "Supported" if h4 <= -0.5 else "Not clearly supported",
         f"rank correlation between turnover and break-even cost is {h4:.2f} over 7 models"),
        ("H5. Accuracy weakly predicts Sharpe", "Supported" if abs(s["accuracy_rank_corr"]) < 0.5 else "Not supported",
         f"rank correlation {s['accuracy_rank_corr']:.2f} over 7 models (very small sample)"),
    ], columns=["Hypothesis", "Verdict", "Evidence"])

    # figures
    show = ["Nifty 100 index (price)", "equal_weight", "min_variance", f"{best_ml}|mv_turnover", "momentum|mv_turnover"]
    f, (a1, a2) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, height_ratios=[2, 1])
    for k, col in zip(show, [GREY, "black", GREEN, BLUE, RED]):
        w = (1 + net[k]).cumprod()
        a1.plot(net.date, w, color=col, lw=1.1, label=name(k).replace(" · mean-variance + turnover penalty", ""))
        a2.plot(net.date, w / w.cummax().clip(lower=1) - 1, color=col, lw=0.8)
    a1.set_ylabel("Growth of 1 rupee, net")
    a2.set_ylabel("Drawdown")
    a1.legend(frameon=False, fontsize=7)
    wealth = fig(f, "Cumulative net wealth and drawdown")

    f, axes = plt.subplots(2, 3, figsize=(7, 4.2))
    for ax, m in zip(axes.flat, ["momentum", *lab.ML]):
        ax.hist(nulls[f"all|{m}|mv_turnover"], bins=30, color=GREY)
        ax.axvline(main_p.real_sharpe[m], color=RED, lw=1.8)
        ax.set_title(f"{NAMES[m]}  (p = {main_p.p_value[m]:.3f})", fontsize=8)
        ax.set_yticks([])
    f.supxlabel("Net Sharpe ratio: grey = 1,000 placebos, red = real forecasts", fontsize=8)
    hist = fig(f, "Placebo distributions")

    f, ax = plt.subplots(figsize=(7, 3.4))
    for k in ["equal_weight", "min_variance", f"{best_ml}|mv_turnover", "neural_net|mv_turnover", f"{best_ml}|max_sharpe"]:
        d = cost[cost.strategy == k].drop_duplicates("cost_bps")
        if len(d):
            ax.plot(d.cost_bps, d.sharpe, marker="o", ms=3, label=name(k))
    ax.set_xlabel("Cost, basis points per rupee traded")
    ax.set_ylabel("Net Sharpe")
    ax.legend(frameon=False, fontsize=7)
    costfig = fig(f, "Sharpe ratio against trading cost")

    f, ax = plt.subplots(figsize=(7, 2.2))
    lbl = {"forecast": "Forecast model", "risk_model": "Risk model", "allocator": "Allocator", "cap": "Position cap"}
    ax.barh([lbl[i] for i in share.index], share, color=BLUE)
    for i, v in enumerate(share):
        ax.text(v, i, f" {v:.0%}", va="center")
    ax.set_xlim(0, share.max() * 1.15)
    ax.set_xlabel("Share of net Sharpe variance across 84 configurations")
    decomp = fig(f, "Variance decomposition")

    f, ax = plt.subplots(figsize=(7, 2.8))
    ax.plot(ctrl.true_ic, ctrl.detection_rate, marker="o", color=BLUE)
    ax.axhline(0.8, ls=":", color=GREY)
    ax.set_xlabel("True information coefficient of the synthetic forecast")
    ax.set_ylabel("Share detected (p ≤ 0.05)")
    ax.set_ylim(-0.03, 1.03)
    power = fig(f, "Detection power")

    front, front_date = frontier()

    official = pd.read_csv(lab.DATA / "benchmark_ew.csv", parse_dates=["date"]).set_index("date").close
    levels = official.reindex([pd.Timestamp(s["first"]), *net.date], method="ffill").to_numpy()
    off = levels[1:] / levels[:-1] - 1
    check = (f"Data check: the equal-weight portfolio built here has a {np.corrcoef(off, net.equal_weight)[0, 1]:.3f} monthly correlation "
             f"with NSE's official Nifty 100 Equal Weight index ({np.prod(1 + net.equal_weight) ** (12 / len(off)) - 1:.1%} a year after costs, "
             f"against {np.prod(1 + off) ** (12 / len(off)) - 1:.1%} for the index).")

    cols = ["strategy", "ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "turnover_monthly", "cost_drag_annual"]
    head = ["Strategy", "Return", "Volatility", "Sharpe", "Sortino", "Max drawdown", "Turnover / month", "Cost / year"]
    pf = {"Return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}", "Sortino": "{:.2f}", "Max drawdown": "{:.0%}",
          "Turnover / month": "{:.0%}", "Cost / year": "{:.2%}"}
    p = perf[cols].set_axis(head, axis=1)
    p["Strategy"] = p.Strategy.map(name)
    primary = p[~p.Strategy.str.contains("maximum Sharpe|· mean-variance$")]
    pl = plc[plc.allocator == "mv_turnover"][["placebo", "model", "real_sharpe", "null_median", "null_p95", "p_value", "p_holm", "real_turnover", "null_turnover"]]
    pl = pl.assign(model=pl.model.map(NAMES), placebo=pl.placebo.map({"all": "All stocks", "within_sector": "Within sector"}))
    pl.columns = ["Placebo", "Model", "Real Sharpe", "Placebo median", "Placebo 95th pct", "p", "Holm p", "Real turnover", "Placebo turnover"]
    others_p = plc[plc.model.isin(lab.ML) & (plc.allocator != "mv_turnover")]
    n_other = int((others_p.p_holm <= 0.05).sum())
    b = be.assign(strategy=be.strategy.map(name))
    b = b[~b.strategy.str.contains("maximum Sharpe|· mean-variance$")]
    b["breakeven_bps"] = b.breakeven_bps.map(lambda v: "never beats equal weight" if v == 0 else ("any cost" if np.isinf(v) else f"{v:.0f}"))
    b.columns = ["Strategy", "Cost (bps) at which it stops beating equal weight on mean return"]
    a = acc.assign(model=acc.model.map(NAMES))
    a.columns = ["Model", "Mean monthly IC", "IC t-statistic", "Net Sharpe"]

    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Alpha or artefact</title>
<style>
:root{{--bg:#fff;--fg:#0f172a;--mut:#475569;--line:#e2e8f0;--card:#f8fafc}}
@media (prefers-color-scheme:dark){{:root:not([data-theme="light"]){{--bg:#0b1120;--fg:#e2e8f0;--mut:#94a3b8;--line:#1e293b;--card:#111a2e}}}}
:root[data-theme="dark"]{{--bg:#0b1120;--fg:#e2e8f0;--mut:#94a3b8;--line:#1e293b;--card:#111a2e}}
body{{background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,sans-serif;max-width:820px;margin:0 auto;padding:32px 16px}}
h1{{line-height:1.2;margin-bottom:4px}} h2{{margin-top:40px;border-bottom:1px solid var(--line);padding-bottom:4px}}
.sub{{color:var(--mut)}} .answer{{background:var(--card);border-left:4px solid {BLUE};padding:14px 18px;border-radius:6px}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;font-size:13px;width:100%}} th,td{{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}}
figure{{margin:16px 0}} img{{width:100%;border-radius:8px;border:1px solid var(--line)}}
</style>
<h1>Alpha or artefact?</h1>
<p class="sub">A placebo-controlled audit of machine learning portfolios in the Nifty 100 · {s['first']} to {s['last']} ({s['months']} months, out of sample)</p>
<div class="answer"><strong>{answer}</strong><br>
Best ML portfolio: {NAMES[best_ml]}, net Sharpe {ml_sr[best_ml]:.2f}, against {sr['equal_weight']:.2f} for equal weight and {sr['min_variance']:.2f} for minimum variance.
A second, secondary placebo that swaps forecasts only within a sector is passed by {", ".join(sect_passed) or "no model"}.
The test reliably detects (80% of the time) {floor}, far above the {acc.mean_ic.max():.3f} best measured here, so weak real skill could go unnoticed.</div>

<h2>Question and hypotheses</h2>
<p>Do machine learning forecasts know something about <em>which</em> stock will do better, or would any forecasts of the same shape do as well once the optimizer and limits have acted? Each real forecast is compared with {s['placebo_runs']:,} fake ones that hand every stock another stock's forecast and keep that pairing through time.</p>
{table(verdicts, {})}

<h2>Data and method</h2>
<ul>
<li>Nifty 100 members as they stood at each month end, including stocks later removed or delisted.</li>
<li>NSE daily prices adjusted for splits, bonuses and demergers. Dividends are excluded from all strategies and the index.</li>
<li>Signal at month end, trade at the next day's close, hold one month.</li>
<li>Models train only on months that had finished, and refit once a year. Hyperparameters were fixed before testing.</li>
<li>Primary portfolio: Ledoit-Wolf risk, long only, 10% cap, turnover penalty, 25 bps cost per rupee traded.</li>
<li>Sharpe ratios are in excess of the NIFTY 1D Rate Index.</li>
</ul>
<p>{check}</p>

<h2>Performance after costs</h2>
{table(primary, pf)}
{wealth}

<h2>Placebo test</h2>
{hist}
{table(pl, {"Real Sharpe": "{:.2f}", "Placebo median": "{:.2f}", "Placebo 95th pct": "{:.2f}", "p": "{:.3f}", "Holm p": "{:.3f}", "Real turnover": "{:.0%}", "Placebo turnover": "{:.0%}"})}
<p>The all-stock placebo is the primary test in the protocol. The within-sector version is secondary. Secondary allocators (maximum Sharpe, plain mean-variance): {n_other} of {len(others_p)} ML tests pass after Holm correction.</p>

<h2>Can the test see real skill?</h2>
<p>Synthetic forecasts with a known amount of future information go through the same pipeline. They use future data on purpose and are never a tradable result.</p>
{power}
{table(ctrl.set_axis(["True IC", "Realised IC", "Detection rate", "Draws"], axis=1), {"True IC": "{:.2f}", "Realised IC": "{:.3f}", "Detection rate": "{:.0%}"})}
<p>Measured skill of the actual models:</p>
{table(a, {"Mean monthly IC": "{:.3f}", "IC t-statistic": "{:.2f}", "Net Sharpe": "{:.2f}"})}

<h2>Where does performance come from?</h2>
{decomp}
<p>{s['trials']} configurations were tried. The best was {' · '.join(NAMES.get(p, p) for p in s['best_config'].split(' / ')[:3])} with a {float(s['best_config'].split(' / ')[3]):.0%} cap (net Sharpe {s['best_sharpe']:.2f}). Its deflated Sharpe probability is {s['best_deflated_prob']:.2f}; values under 0.95 are consistent with picking the luckiest of many trials.</p>

<h2>Trading costs</h2>
{costfig}
{table(b, {})}

<h2>Markowitz frontier at {front_date}</h2>
<p>This picture uses the past year's returns as if they were the future. It shows how the optimizer works and is not a forecast.</p>
{front}

<h2>Limitations</h2>
<ul>
<li>{s['months']} months and one market. A "not supported" result does not prove ML has no value.</li>
<li>Membership and prices are public reconstructions, not official exchange files.</li>
<li>No dividends, price impact or taxes on gains. One flat cost rate stands in for all trading frictions.</li>
<li>Demergers are neutralised by assuming the spun-off shares were worth the price drop.</li>
<li>A delisted stock is assumed sold at its last traded price.</li>
<li>Price and volume predictors only. No fundamentals, news or macro data.</li>
<li>Sector labels come from sector index membership; many stocks fall into "other".</li>
<li>Past data informed common modelling choices. Only forward paper trading from 2027 is fully clean.</li>
</ul>

<h2>Reproduce</h2>
<p><code>pip install -r requirements.txt && python -m pytest -q tests && python run.py && python report.py</code></p>
<p class="sub">Data: NSEDATA4ME, india-index-pit-universe and nse-quant-lab on GitHub (commits in data/SOURCES.md). Research use only, not investment advice.</p>
</html>"""
    (ROOT / "report.html").write_text(html)
    print(answer)
    print(verdicts.to_string(index=False))


if __name__ == "__main__":
    main()
