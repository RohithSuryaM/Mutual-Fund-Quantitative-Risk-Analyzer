# 📈 Mutual Funds Quantitative Analyzer

A powerful, interactive Streamlit application that performs deep quantitative analysis on Indian Mutual Fund schemes using historical NAV data, benchmark indices, and advanced statistical models.

---

## 🚀 Features

- 📊 **NAV & Returns Overview**
  - Daily and cumulative NAV plots
  - Periodic CAGR (1M, 3M, 6M, 1Y, etc.)
  - Rolling CAGR analysis (1Y, 3Y)

- 📉 **Risk Metrics**
  - Volatility (Rolling & Static)
  - Max Drawdown & Drawdown curves

- 🔮 **Forecasting**
  - Forecast future NAVs using Facebook Prophet
  - Visual comparison of projected fund performance

- 🖐 **Risk-Adjusted Metrics**
  - Sharpe Ratio (Annualized, Rolling)
  - Sortino Ratio (Annualized, Rolling)

- 📉 **CAPM Analysis**
  - Alpha, Beta, Treynor Ratio
  - Rolling CAPM metrics with visual plots

- 🏆 **Scoring**
  - Composite fund scoring using CAGR, Sharpe, Drawdown, and Volatility
  - Risk-Return Matrix quadrant analysis

- 🔍 **Clustering**
  - KMeans clustering of mutual funds based on selected risk/return features
  - 2D & 3D interactive plots for visual understanding

---

## 📂 Input Requirements

### 🧾 Mutual Funds
- Select any combination of mutual fund schemes from the UI. Data is fetched live via [Mftool](https://pypi.org/project/mftool/).

### 📈 Benchmark Index
- Upload a benchmark index CSV file (e.g., NIFTY 100) in the following format:

```csv
Index Name,Date,Open,High,Low,Close
NIFTY 100,01 Jan 2021,12345,12500,12200,12400
...
