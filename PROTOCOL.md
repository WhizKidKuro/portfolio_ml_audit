# Study protocol (written before the first result)

## Question
Do machine learning return forecasts add stock-specific value to a Nifty 100 portfolio after trading costs?

## Fixed design
| Item | Choice |
|---|---|
| Universe | Nifty 100 members at each month end (point in time), with at least 126 trading days of history |
| Signal date / trade date | Last trading day of the month / close of the next trading day |
| Training | Expanding window from January 2015, labels ending before the signal date, refit every 12 months |
| Test | Signals from December 2017 to the last month with a full holding period |
| Models | Historical mean, momentum 12-1, ridge, elastic net, random forest, gradient boosting, neural network |
| Hyperparameters | Fixed in `lab.py`, no tuning |
| Forecast scaling | alpha = 0.05 x stock volatility x z-score of forecast; expected return = 1% + alpha |
| Primary portfolio | Ledoit-Wolf covariance, mean-variance with turnover penalty, 10% cap, long only |
| Primary cost | 25 basis points per rupee traded |
| Placebo | 1,000 identity permutations, persistent through time |
| Positive control | Synthetic forecasts with information coefficient 0, 0.02, 0.05, 0.10 |

## Hypotheses
- H1: an ML model's net Sharpe ratio exceeds 95% of its placebo runs (Holm correction over the 5 ML models).
- H2: an ML portfolio beats equal weight and minimum variance (block bootstrap, SPA test).
- H3: risk model, allocator and cap explain more net Sharpe variation than the forecasting model.
- H4: higher costs remove the advantage of high-turnover models first.
- H5: rank correlation between forecast accuracy and net Sharpe across models is weak.

## Deviations from the earlier proposal
- Test starts in 2018 (proposal: 2015), because membership history starts in 2015 and training needs 3 years.
- Prices and membership come from public reconstructions on GitHub, not direct NSE downloads.

## Added with the code, before the first result
- Secondary placebo: permutation within sector only.
- Secondary allocators: maximum Sharpe and mean-variance without turnover penalty.
- Demerger ex-dates have their price drop removed.
