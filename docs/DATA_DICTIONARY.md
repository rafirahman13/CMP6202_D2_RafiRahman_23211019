# Data dictionary — UCI Taiwanese Bankruptcy Prediction (id 572)

Source: UCI Machine Learning Repository, DOI 10.24432/C5004D, CC BY 4.0. 6,819 firms; target `Bankrupt?` (1 = bankrupt, 220 firms, 3.23%). Data collected from the Taiwan Economic Journal, 1999–2009.

| # | Feature | Type | Unique | Min | Median | Max | % zero |
|---|---|---|---|---|---|---|---|
| 1 | ROA(C) before interest and depreciation before interest | float64 | 3,333 | 0 | 0.5027 | 1 | 0.0 |
| 2 | ROA(A) before interest and % after tax | float64 | 3,151 | 0 | 0.5598 | 1 | 0.0 |
| 3 | ROA(B) before interest and depreciation after tax | float64 | 3,160 | 0 | 0.5523 | 1 | 0.0 |
| 4 | Operating Gross Margin | float64 | 3,781 | 0 | 0.606 | 1 | 0.0 |
| 5 | Realized Sales Gross Margin | float64 | 3,788 | 0 | 0.606 | 1 | 0.0 |
| 6 | Operating Profit Rate | float64 | 3,376 | 0 | 0.999 | 1 | 0.0 |
| 7 | Pre-tax net Interest Rate | float64 | 3,789 | 0 | 0.7975 | 1 | 0.0 |
| 8 | After-tax net Interest Rate | float64 | 3,604 | 0 | 0.8094 | 1 | 0.0 |
| 9 | Non-industry income and expenditure/revenue | float64 | 2,551 | 0 | 0.3035 | 1 | 0.0 |
| 10 | Continuous interest rate (after tax) | float64 | 3,617 | 0 | 0.7816 | 1 | 0.0 |
| 11 | Operating Expense Rate | float64 | 2,966 | 0 | 0.0002778 | 9.99e+09 | 0.0 |
| 12 | Research and development expense rate | float64 | 1,536 | 0 | 5.09e+08 | 9.98e+09 | 20.9 |
| 13 | Cash flow rate | float64 | 5,557 | 0 | 0.4651 | 1 | 0.0 |
| 14 | Interest-bearing debt interest rate | float64 | 1,080 | 0 | 0.000321 | 9.9e+08 | 13.1 |
| 15 | Tax rate (A) | float64 | 2,488 | 0 | 0.07349 | 1 | 37.7 |
| 16 | Net Value Per Share (B) | float64 | 2,278 | 0 | 0.1844 | 1 | 0.0 |
| 17 | Net Value Per Share (A) | float64 | 2,285 | 0 | 0.1844 | 1 | 0.0 |
| 18 | Net Value Per Share (C) | float64 | 2,284 | 0 | 0.1844 | 1 | 0.0 |
| 19 | Persistent EPS in the Last Four Seasons | float64 | 1,358 | 0 | 0.2245 | 1 | 0.0 |
| 20 | Cash Flow Per Share | float64 | 1,545 | 0 | 0.3225 | 1 | 0.0 |
| 21 | Revenue Per Share (Yuan ¥) | float64 | 3,807 | 0 | 0.02738 | 3.02e+09 | 0.0 |
| 22 | Operating Profit Per Share (Yuan ¥) | float64 | 1,236 | 0 | 0.1042 | 1 | 0.0 |
| 23 | Per Share Net profit before tax (Yuan ¥) | float64 | 1,522 | 0 | 0.1797 | 1 | 0.0 |
| 24 | Realized Sales Gross Profit Growth Rate | float64 | 5,583 | 0 | 0.0221 | 1 | 0.0 |
| 25 | Operating Profit Growth Rate | float64 | 6,249 | 0 | 0.848 | 1 | 0.0 |
| 26 | After-tax Net Profit Growth Rate | float64 | 6,246 | 0 | 0.6894 | 1 | 0.0 |
| 27 | Regular Net Profit Growth Rate | float64 | 6,253 | 0 | 0.6894 | 1 | 0.0 |
| 28 | Continuous Net Profit Growth Rate | float64 | 6,270 | 0 | 0.2176 | 1 | 0.0 |
| 29 | Total Asset Growth Rate | float64 | 1,751 | 0 | 6.4e+09 | 9.99e+09 | 0.0 |
| 30 | Net Value Growth Rate | float64 | 4,502 | 0 | 0.000462 | 9.33e+09 | 0.0 |
| 31 | Total Asset Return Growth Rate Ratio | float64 | 2,903 | 0 | 0.264 | 1 | 0.0 |
| 32 | Cash Reinvestment % | float64 | 3,599 | 0 | 0.3804 | 1 | 0.0 |
| 33 | Current Ratio | float64 | 6,132 | 0 | 0.01059 | 2.75e+09 | 0.0 |
| 34 | Quick Ratio | float64 | 6,094 | 0 | 0.007412 | 9.23e+09 | 0.0 |
| 35 | Interest Expense Ratio | float64 | 3,794 | 0 | 0.6307 | 1 | 0.0 |
| 36 | Total debt/Total net worth | float64 | 5,518 | 0 | 0.005546 | 9.94e+09 | 0.0 |
| 37 | Debt ratio % | float64 | 4,208 | 0 | 0.1114 | 1 | 0.0 |
| 38 | Net worth/Assets | float64 | 4,208 | 0 | 0.8886 | 1 | 0.0 |
| 39 | Long-term fund suitability ratio (A) | float64 | 6,523 | 0 | 0.005665 | 1 | 0.0 |
| 40 | Borrowing dependency | float64 | 4,338 | 0 | 0.3726 | 1 | 0.0 |
| 41 | Contingent liabilities/Net worth | float64 | 1,855 | 0 | 0.005366 | 1 | 0.0 |
| 42 | Operating profit/Paid-in capital | float64 | 4,423 | 0 | 0.1041 | 1 | 0.0 |
| 43 | Net profit before tax/Paid-in capital | float64 | 4,785 | 0 | 0.1785 | 1 | 0.0 |
| 44 | Inventory and accounts receivable/Net value | float64 | 5,289 | 0 | 0.4001 | 1 | 0.0 |
| 45 | Total Asset Turnover | float64 | 381 | 0 | 0.1184 | 1 | 0.1 |
| 46 | Accounts Receivable Turnover | float64 | 1,593 | 0 | 0.0009678 | 9.74e+09 | 0.1 |
| 47 | Average Collection Days | float64 | 5,451 | 0 | 0.006573 | 9.73e+09 | 0.1 |
| 48 | Inventory Turnover Rate (times) | float64 | 2,397 | 0 | 0.0007647 | 9.99e+09 | 0.0 |
| 49 | Fixed Assets Turnover Frequency | float64 | 2,451 | 0 | 0.0005931 | 9.99e+09 | 0.1 |
| 50 | Net Worth Turnover Rate (times) | float64 | 741 | 0 | 0.02952 | 1 | 0.0 |
| 51 | Revenue per person | float64 | 5,667 | 0 | 0.01862 | 8.81e+09 | 0.0 |
| 52 | Operating profit per person | float64 | 3,023 | 0 | 0.3959 | 1 | 0.0 |
| 53 | Allocation rate per person | float64 | 6,768 | 0 | 0.007844 | 9.57e+09 | 0.1 |
| 54 | Working Capital to Total Assets | float64 | 6,819 | 0 | 0.8103 | 1 | 0.0 |
| 55 | Quick Assets/Total Assets | float64 | 6,819 | 0 | 0.3865 | 1 | 0.0 |
| 56 | Current Assets/Total Assets | float64 | 6,819 | 0 | 0.5148 | 1 | 0.0 |
| 57 | Cash/Total Assets | float64 | 6,819 | 0 | 0.07489 | 1 | 0.0 |
| 58 | Quick Assets/Current Liability | float64 | 6,819 | 0 | 0.007909 | 8.82e+09 | 0.0 |
| 59 | Cash/Current Liability | float64 | 6,816 | 0 | 0.004904 | 9.65e+09 | 0.0 |
| 60 | Current Liability to Assets | float64 | 6,819 | 0 | 0.0827 | 1 | 0.0 |
| 61 | Operating Funds to Liability | float64 | 6,819 | 0 | 0.3486 | 1 | 0.0 |
| 62 | Inventory/Working Capital | float64 | 6,593 | 0 | 0.2772 | 1 | 0.0 |
| 63 | Inventory/Current Liability | float64 | 6,590 | 0 | 0.006497 | 9.91e+09 | 3.3 |
| 64 | Current Liabilities/Liability | float64 | 6,627 | 0 | 0.8069 | 1 | 0.0 |
| 65 | Working Capital/Equity | float64 | 6,819 | 0 | 0.736 | 1 | 0.0 |
| 66 | Current Liabilities/Equity | float64 | 6,819 | 0 | 0.3297 | 1 | 0.0 |
| 67 | Long-term Liability to Current Assets | float64 | 4,249 | 0 | 0.001975 | 9.54e+09 | 37.7 |
| 68 | Retained Earnings to Total Assets | float64 | 6,819 | 0 | 0.9377 | 1 | 0.0 |
| 69 | Total income/Total expense | float64 | 6,819 | 0 | 0.002336 | 1 | 0.0 |
| 70 | Total expense/Assets | float64 | 6,819 | 0 | 0.02267 | 1 | 0.0 |
| 71 | Current Asset Turnover Rate | float64 | 6,261 | 0 | 0.0001988 | 1e+10 | 0.0 |
| 72 | Quick Asset Turnover Rate | float64 | 5,377 | 0 | 0.0002248 | 1e+10 | 0.0 |
| 73 | Working capitcal Turnover Rate | float64 | 6,819 | 0 | 0.594 | 1 | 0.0 |
| 74 | Cash Turnover Rate | float64 | 4,023 | 0 | 1.08e+09 | 1e+10 | 0.0 |
| 75 | Cash Flow to Sales | float64 | 6,819 | 0 | 0.6716 | 1 | 0.0 |
| 76 | Fixed Assets to Assets | float64 | 6,814 | 0 | 0.1969 | 8.32e+09 | 0.1 |
| 77 | Current Liability to Liability | float64 | 6,627 | 0 | 0.8069 | 1 | 0.0 |
| 78 | Current Liability to Equity | float64 | 6,819 | 0 | 0.3297 | 1 | 0.0 |
| 79 | Equity to Long-term Liability | float64 | 4,251 | 0 | 0.1123 | 1 | 0.0 |
| 80 | Cash Flow to Total Assets | float64 | 6,819 | 0 | 0.6454 | 1 | 0.0 |
| 81 | Cash Flow to Liability | float64 | 6,819 | 0 | 0.4598 | 1 | 0.0 |
| 82 | CFO to Assets | float64 | 6,819 | 0 | 0.5933 | 1 | 0.0 |
| 83 | Cash Flow to Equity | float64 | 6,819 | 0 | 0.315 | 1 | 0.0 |
| 84 | Current Liability to Current Assets | float64 | 6,819 | 0 | 0.0276 | 1 | 0.0 |
| 85 | Liability-Assets Flag | int64 | 2 | 0 | 0 | 1 | 99.9 |
| 86 | Net Income to Total Assets | float64 | 6,819 | 0 | 0.8106 | 1 | 0.0 |
| 87 | Total assets to GNP price | float64 | 6,818 | 0 | 0.002085 | 9.82e+09 | 0.0 |
| 88 | No-credit Interval | float64 | 6,819 | 0 | 0.6239 | 1 | 0.0 |
| 89 | Gross Profit to Sales | float64 | 6,816 | 0 | 0.606 | 1 | 0.0 |
| 90 | Net Income to Stockholder's Equity | float64 | 6,819 | 0 | 0.8412 | 1 | 0.0 |
| 91 | Liability to Equity | float64 | 6,819 | 0 | 0.2788 | 1 | 0.0 |
| 92 | Degree of Financial Leverage (DFL) | float64 | 6,240 | 0 | 0.02681 | 1 | 0.0 |
| 93 | Interest Coverage Ratio (Interest expense to EBIT) | float64 | 6,240 | 0 | 0.5653 | 1 | 0.0 |
| 94 | Net Income Flag | int64 | 1 | 1 | 1 | 1 | 0.0 |
| 95 | Equity to Liability | float64 | 6,819 | 0 | 0.0338 | 1 | 0.0 |
