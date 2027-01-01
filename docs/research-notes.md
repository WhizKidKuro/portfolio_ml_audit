# Research notes

Observations, decisions and what they mean. Numbers come from `results/` (1,000 placebo runs).
Test period: 105 months, January 2018 to October 2026. Terms are explained in `methodology.md`.

## Main results (after 25 basis points of cost)
| Portfolio | Sharpe | Annual return | Worst fall |
|---|---|---|---|
| Ridge | 0.41 | 11.0% | -25% |
| Historical mean | 0.37 | 10.9% | -25% |
| Equal weight | 0.31 | 9.5% | -37% |
| Nifty 100 index (price) | 0.30 | 9.2% | -32% |
| Minimum variance | 0.28 | 8.4% | -24% |

The index row has no trading cost.

## Observations and interpretation
**Ridge ranks first, but the evidence is weak.**
Its p-value against the all-stock placebo is 0.017. After the Holm correction it is 0.085, above 0.05.
No ML model passes this test. "Not passed" does not prove there is no skill.

**The within-sector placebo gives a different answer.**
Ridge (0.020), elastic net (0.030) and neural network (0.020) pass after correction.
This was the secondary test, so it is a lead for further study and does not replace the main result.

**Beating the simple benchmarks is not shown.**
Ridge is 0.10 Sharpe above equal weight, but the 95% range is -0.21 to 0.43, which includes zero.
SPA p-values are 0.55 against equal weight and 0.25 against minimum variance.

**The test can miss small skill.**
| True IC | How often detected |
|---|---|
| 0.00 | 2.5% (false alarms) |
| 0.02 | 10% |
| 0.05 | 40% |
| 0.10 | 90% |

The models' measured IC is about 0.03. Skill of that size would usually go undetected.
Each row uses 40 random draws, so the percentages are approximate.

**Design choices matter as much as the model.**
Share of the differences in Sharpe: allocator 42%, forecast 41%, stock cap 16%, risk estimate 0.3%.

**Trading costs matter.**
Ridge trades about 25% of the portfolio each month and stops beating equal weight near 43 basis points.
Gradient boosting trades most (31%) and does not beat equal weight even at zero cost.
Historical mean trades little (9%) and stays ahead up to about 125 basis points.

**Accurate forecasts did not reliably give better portfolios.**
Rank correlation between IC and Sharpe across the 7 forecasts is 0.32.
Seven points are too few for a firm conclusion.

**The best configuration is less impressive than it looks.**
Of 88 tried, the best has Sharpe 0.42. Its deflated Sharpe probability is 0.73, below the usual 0.95.

## Hypotheses from `PROTOCOL.md`
| Hypothesis | Outcome |
|---|---|
| H1: an ML model beats its placebo after correction | Not supported by the main test |
| H2: ML beats equal weight and minimum variance | Not supported |
| H3: design choices explain more than the model | Supported (59% against 41%), descriptive only |
| H4: high-turnover models lose their edge first | Roughly consistent, no formal test |
| H5: accuracy and Sharpe are weakly related | Consistent, small sample |

## Decisions taken
| Decision | Reason |
|---|---|
| Test starts in 2018 | membership data starts in 2015 and training needs 3 years |
| Public GitHub data instead of yfinance | yfinance omits delisted stocks |
| Demerger price drops removed | a company splitting in two looks like a crash in raw prices |
| Own fast solver (`numba`) | thousands of portfolios per month must be solved |
| Solver compared with CVXPY in tests | an independent check of the answers |
| `--quick` writes to `results_quick/` | a quick run once overwrote the full results |
