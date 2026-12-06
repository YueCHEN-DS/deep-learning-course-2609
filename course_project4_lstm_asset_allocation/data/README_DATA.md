# Dataset Guide (Student Release)

**Public release range:** 2005-01-03 to 2023-12-29 (4,781 trading days)  
**Extended walk-forward range:** 2005-01-03 to 2025-12-30 (5,283 trading days)  
**Investable ETF columns:** QQQ, SPY, IWM, IEF, TLT, GLD, SHY  
**Other observed columns:** VIX, IRX

Every row is aligned to a common trading-day calendar for the seven ETFs.

## Files

- `market_data.csv` — Date, seven ETF adjusted closing prices, VIX, IRX (2005-01-03 to 2023-12-29, 4,781 trading days).
- `market_data_2005_2025.csv` — Date, seven ETF adjusted closing prices, VIX, IRX (2005-01-03 to 2025-12-30, 5,283 trading days for Stage 8 walk-forward evaluation).
- `asset_prices_adjusted.csv` — Date and seven ETF adjusted closing prices (2005-01-03 to 2023-12-29).
- `market_context.csv` — Date, VIX, IRX (2005-01-03 to 2023-12-29).
- `market_data_public.xlsx` — Spreadsheet view of the student-release observations.

## Units and meaning

- ETF values are split/distribution-adjusted closes; **returns** are computed as `P[t]/P[t-1] - 1`.
- VIX is a volatility index level and **cannot** be traded as an eighth ETF in this project.
- IRX is a 13-week U.S. Treasury bill yield indicator **in percent**, not a tradable ETF or the project's cash yield.
- Cash is a **portfolio weight** with 0% simulated interest; there is no CASH price series.
- Blank IRX values are not zeros. Handle them causally or choose not to use IRX.

## Data quality (`market_data.csv`)

- Public release rows: 4,781
- Missing values among the seven investable ETF columns: 0
- Missing VIX values: 0
- Missing IRX observations: 5
- Strictly increasing dates: True
- Student release ends: 2023-12-29

## Source and reproducibility

Teaching snapshot prepared from publicly available daily U.S. market data, including distribution/split-adjusted ETF closing prices and market indicators. See `Project_Instructions.md` for full assignment rules.

For teaching/research simulation only; not an investment recommendation.
