# Methodology

This file explains how the study works, for a reader new to investing and machine learning.
Read it first, then `research-notes.md`, then `limitations.md`.

## 1. The question
Can a machine learning (ML) model pick Indian stocks well enough to help a portfolio, after paying trading costs?

A **portfolio** is a set of stocks, each with a **weight** (the share of your money in it).
A portfolio can do well by luck, or because of how it was built. The study tries to separate those from forecasting skill.

## 2. The project structure
```
portfolio-ml-audit/
├── PROTOCOL.md      questions and settings, written before the first result
├── README.md        how to run the project
├── requirements.txt Python libraries needed
├── prepare.py       rebuilds data/ from the public source repositories
├── lab.py           the building blocks: data, models, optimizer, backtest, metrics
├── run.py           runs every experiment and writes results/
├── report.py        turns results/ into report.html
├── report.html      the readable results
├── data/            prices, index membership, benchmarks, cash rate
├── results/         numbers produced by run.py
├── tests/           automatic checks of the code
└── docs/            the three explanation files
```
The flow is: `prepare.py` → `data/` → `run.py` (uses `lab.py`) → `results/` → `report.py` → `report.html`.

## 3. The data
- **Universe:** the Nifty 100, India's 100 large listed companies.
- **Point-in-time membership:** each month uses the companies that were in the index *then*.
  Using today's list for the past would keep only survivors. This error is called **survivorship bias**.
- A stock also needs at least 126 trading days (about 6 months) of history.
- **Benchmarks:** the Nifty 100 index, and an index of cash-like overnight interest (the "risk-free" rate).

## 4. One month, step by step
1. On the last trading day of the month, compute **features** from past prices and trading value.
2. Each model **forecasts** which stocks will do better than others next month.
3. The **optimizer** turns forecasts into weights.
4. The trade happens at the close of the *next* trading day.
5. The portfolio is held for a month. Its return is recorded, minus costs.

Using information that was not available at the time is called **look-ahead bias**.
The one-day gap and the training rule below are there to prevent it.

### Features
| Name | Plain meaning |
|---|---|
| `rev_1m` | return over the last month |
| `mom_6_1`, `mom_12_1` | return over about 6 and 12 months, skipping the latest month |
| `vol_3m`, `vol_12m` | how much the price jumps around (volatility) |
| `beta` | how strongly the stock moves with the group |
| `liquidity` | how much money trades in it |
| `amihud` | how much the price moves per rupee traded |
| `value_trend` | whether recent trading is above its usual level |
| `max_day` | biggest single-day gain in the last month |

Each feature is converted to a rank between -1 and 1. One extreme value then cannot dominate.

### What the models predict
The target is each stock's **rank** by next month's return among all members.

## 5. Training without cheating
Training uses an **expanding window**: all months from January 2015 up to the signal date.
A month is used only if its holding period has already ended.
Models are retrained every 12 months. Rows are never shuffled, because time order matters.
Settings are fixed in `lab.py` and were not tuned.

## 6. The models
| Model | Simple idea |
|---|---|
| Historical mean | stocks with higher past average returns continue |
| Momentum 12-1 | recent winners continue |
| Ridge | a weighted sum of features, with weights kept small |
| Elastic net | like ridge, and can set weak weights to zero |
| Random forest | average of many small decision trees |
| Gradient boosting | small trees added one by one, each fixing earlier errors |
| Neural network | two small layers (16 and 8 units) that can learn curved patterns |

The first two are simple rules. The other five are the ML models.

## 7. Building the portfolio
Forecasts become expected returns: `1% + 0.05 × volatility × z-score`.
A **z-score** says how far a forecast is from the average forecast.

A **covariance matrix** describes how stocks move together.
The main version uses **Ledoit-Wolf shrinkage**, which reduces noise in that estimate.

The **mean-variance optimizer** (Markowitz) balances three things:
- higher expected return,
- lower risk,
- less trading (the **turnover penalty**).

Rules: no short selling, all money invested, at most 10% in one stock.

Other allocators are also run: maximum Sharpe, mean-variance without the penalty, and minimum variance.
**Equal weight** (the same amount in every stock) is the simplest comparison.

## 8. Costs
The main cost is 25 basis points (0.25%) of every rupee traded.
0, 10, 50 and 100 basis points are also tried.

## 9. Metrics
| Metric | Meaning |
|---|---|
| Annual return | yearly growth rate after costs |
| Annual volatility | size of the ups and downs |
| Sharpe ratio | return above cash per unit of volatility (higher is better) |
| Sortino ratio | like Sharpe, counting only bad months as risk |
| Maximum drawdown | worst fall from a peak |
| Turnover | share of the portfolio replaced each month |
| IC | rank correlation between forecast and actual return (0 means no skill) |

## 10. The placebo test (the main idea)
Medicine trials compare a drug with a fake pill. This study does the same with forecasts.

1. Give each stock *another* stock's forecast.
2. Keep the same optimizer, limits and costs.
3. Keep each swap for as long as both stocks stay in the index, so trading stays similar.
4. Repeat 1,000 times.

The 1,000 fake Sharpe ratios show what the machinery achieves without stock-specific information.
The **p-value** is the share of fake runs at least as good as the real one.
A second version swaps only within the same sector.

Testing 5 ML models gives 5 chances to get lucky. The **Holm correction** raises the p-values to allow for that.

## 11. Checking the test itself
A **positive control** feeds in artificial forecasts with a known amount of skill (IC 0, 0.02, 0.05, 0.10).
It shows how often the placebo test notices that skill.

## 12. Other checks
- **Block bootstrap:** resamples 6-month blocks to give a range for the Sharpe difference.
- **SPA test:** asks whether the best of several models beats a benchmark, allowing for the search.
- **Deflated Sharpe:** lowers confidence in the best result because 88 configurations were tried.
- **Shapley decomposition:** splits the differences in Sharpe among model, risk estimate, allocator and cap.
