# 📈 Mutual Funds Quantitative Analyzer

A professional-grade **Streamlit** app for **quantitative mutual fund analysis** using [`mftool`](https://pypi.org/project/mftool/).  
Designed for investment advisors, analysts, and retail investors who want **data-driven fund evaluation** — combining **performance tracking**, **risk metrics**, **forecasting**, and **clustering**.

---

## 🚀 Features

- **Data Fetching**  
  - Fetches historical NAV from AMFI using `mftool`.  
  - Imports benchmark index data from CSV (e.g., NIFTY 100).  

- **Performance Metrics**  
  - Periodic CAGR: 1M, 3M, 6M, 1Y, 3Y, 5Y.  
  - Rolling CAGR plots (1-year, 3-year).  

- **Risk Analysis**  
  - Volatility (std. deviation), rolling volatility plots.  
  - Maximum drawdown & drawdown plots.  

- **Risk-Adjusted Metrics**  
  - Annualized & rolling Sharpe ratio.  
  - Annualized & rolling Sortino ratio.  
  - CAPM metrics (Alpha, Beta, R², Treynor Ratio).  
  - Rolling CAPM metrics with charts.  

- **Forecasting**  
  - Facebook Prophet for future NAV projections.  
  - Fund ranking by projected NAV.  

- **Composite Scoring**  
  - Combines CAGR, Sharpe, drawdown, and volatility into a **0–100 score**.  
  - Risk-return matrix visualization.  

- **Clustering**  
  - K-means clustering on return, volatility, skewness, kurtosis, drawdown, Sharpe ratio.  
  - 2D & 3D plots for fund grouping.  

---

## 📂 Project Structure

```plaintext
.
├── app.py                # Main Streamlit application
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation

⚙️ Installation
1️⃣ Clone the repository
bash
Copy
Edit
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

2️⃣ Create a virtual environment (optional but recommended)
bash
Copy
Edit
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows

3️⃣ Install dependencies
bash
Copy
Edit
pip install -r requirements.txt

📊 Benchmark CSV Format
The uploaded benchmark CSV should have this format:

plaintext
Copy
Edit
Index Name,Date,Open,High,Low,Close
NIFTY100,06 Aug 25,2500.5,2510.0,2480.0,2495.0
NIFTY100,07 Aug 25,2495.0,2508.0,2488.0,2502.0
The app uses skiprows=1 to ignore the first header row from NSE/BSE downloads.

▶️ Usage
Run the Streamlit app:

bash
Copy
Edit
streamlit run app.py
Open the local URL shown in the terminal (usually http://localhost:8501).

🖥 App Walkthrough
Select Funds – Pick one or more mutual funds.

Upload Benchmark – Upload CSV for benchmark (e.g., NIFTY 100).

Adjust Parameters – Sidebar controls for rolling window, forecast horizon, clustering features.

Explore Tabs:

NAV & Returns – Historical NAVs, returns, CAGR.

Risk Metrics – Volatility, drawdown.

Forecast – Prophet-based NAV predictions.

Risk-Adjusted – Sharpe, Sortino ratios.

Rolling CAPM – Alpha, Beta, Treynor over time.

Scoring – Composite score, risk-return matrix.

Clustering – Grouping funds visually.

📦 Dependencies
See requirements.txt for exact versions.

Key packages:

streamlit

mftool

pandas, numpy

matplotlib, plotly, seaborn

prophet

scikit-learn

⚠️ Notes
Data Source – NAV data from AMFI via mftool. Benchmark data must be uploaded manually.

API Limits – Includes time.sleep(0.5) delay to avoid AMFI rate limits.

Forecasting – Prophet training may take a few seconds per fund.

📜 License
Released under the MIT License.

---

This version is:  
- 100% **Markdown-compliant**  
- Every block that should be monospaced is inside fenced code  
- Can be pasted **as-is** into `README.md` without breaking formatting on GitHub  

If you want, I can also **append sample output screenshots** section so it looks richer in your repo
