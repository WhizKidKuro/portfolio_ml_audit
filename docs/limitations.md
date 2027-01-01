# Limitations

What could make the results wrong or narrower than they look. This is not investment advice.
A **threat to validity** is a reason a conclusion might not hold.

## Data
| Limitation | Why it matters |
|---|---|
| Public reconstructions, not direct exchange files | errors in prices or membership would carry into results |
| Dividends excluded | returns are understated, and high-dividend stocks are affected more |
| Demerger fix assumes the new shares equal the price drop | returns around those dates are approximate |
| A missing holding-period return counts as zero, and a delisted stock keeps its last price | losses may be understated |
| Some stocks are grouped as sector `OTHER` | the within-sector placebo is less exact for them |
| Source licences not checked | check them before publishing the `data/` folder |

One check: the equal-weight portfolio moves with the official equal-weight index (correlation 0.999).
Its yearly growth is 9.5% against 9.7% for the index.

## Assumptions
- Every trade happens at the closing price.
- Cost is the same flat rate for all stocks. Large orders moving the price are ignored.
- Taxes are ignored.
- Any amount can be invested without limits from trading volume.

## Study design
| Limitation | Why it matters |
|---|---|
| 105 months | short for telling skill from luck |
| Low detection power (40% at IC 0.05) | real but small skill can be missed |
| One market, large companies only | results may not apply to small companies or other countries |
| Model settings never tuned | tuned models might do better or worse |
| Only price and trading features | no company accounts or news |
| Deflated Sharpe counts 88 configurations | choices made outside them are not counted |

## Review status
Automatic tests in `tests/` cover selected risks, including look-ahead, the solver, the placebo and costs.
Passing tests does not prove the code has no errors.
No independent person has reviewed the code.
