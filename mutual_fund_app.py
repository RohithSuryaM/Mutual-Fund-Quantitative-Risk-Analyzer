import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from mftool import Mftool
from prophet import Prophet
from sklearn.linear_model import LinearRegression
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib import cm
import time

# Initialize Mftool
mf = Mftool()

# Get all scheme codes
all_schemes = mf.get_scheme_codes()
scheme_name_to_code = {v: k for k, v in all_schemes.items()}  # name -> code

# Streamlit app configuration
st.set_page_config(layout="wide")
st.title("📈 Mutual Funds Quantitative Analyzer")

# --- User Inputs ---
selected_scheme_names = st.multiselect(
    "Select Mutual Fund Schemes:",
    options=list(scheme_name_to_code.keys())
)

benchmark_file = st.file_uploader("Upload Benchmark CSV (e.g. NIFTY 100):", type=["csv"])

# --- Sidebar Controls ---
st.sidebar.header("Analysis Parameters")
rolling_window = st.sidebar.slider("Rolling Window (Days) for Volatility", 5, 120, 30, 5)
forecast_horizon = st.sidebar.slider("Forecast Horizon (Years)", 1, 15, 1) * 365
sharpe_window = st.sidebar.slider("Rolling Sharpe Window (Days)", 252, 2520, 756, 252)
sortino_window = st.sidebar.slider("Rolling Sortino Window (Days)", 252, 2520, 756, 252)
capm_window = st.sidebar.slider("Rolling CAPM Window (Days)", 252, 2520, 756, 252)

# Clustering parameters
st.sidebar.subheader("Clustering Settings")
n_clusters = st.sidebar.slider("Number of Clusters", 2, 6, 3)
cluster_features = st.sidebar.multiselect(
    "Features for Clustering",
    options=['Mean Return', 'Volatility', 'Skewness', 'Kurtosis', 'Max Drawdown', 'Sharpe Ratio'],
    default=['Mean Return', 'Volatility', 'Max Drawdown']
)

# --- Core Functions ---
def get_data(selected_scheme_codes, benchmark_df):
    """Fetch and combine fund NAV data with benchmark"""
    funds_nav_df = pd.DataFrame()
    for code in selected_scheme_codes:
        try:
            with st.spinner(f"Fetching data for {mf.get_scheme_details(code)['scheme_name']}..."):
                data = mf.get_scheme_historical_nav(code, as_Dataframe=True)
                name = mf.get_scheme_details(code)['scheme_name']
                funds_nav_df[name] = data['nav']
                time.sleep(0.5)  # Add delay to avoid API rate limits
        except Exception as e:
            st.warning(f"Could not fetch data for scheme {code}: {str(e)}")
            continue

    funds_nav_df = funds_nav_df.apply(pd.to_numeric, errors='coerce')
    funds_nav_df.dropna(inplace=True)
    funds_nav_df.index = pd.to_datetime(funds_nav_df.index, dayfirst=True, errors='coerce')
    funds_nav_df = funds_nav_df[~funds_nav_df.index.isna()]
    funds_nav_df.sort_index(inplace=True)

    # Process benchmark data
    benchmark_df.columns = ['Index Name', 'Date', 'Open', 'High', 'Low', 'Close']

    # Standardize the date format by replacing dashes with spaces (optional)
    benchmark_df['Date'] = benchmark_df['Date'].str.replace('-', ' ', regex=False)
    
    # Robust parsing that works for both "06 Aug 25" and "06 Aug 2025"
    benchmark_df['Date'] = pd.to_datetime(benchmark_df['Date'], dayfirst=True, errors='coerce')
    
    # Drop rows with invalid dates (parsing failures)
    benchmark_df.dropna(subset=['Date'], inplace=True)
    
    # Set the date as index and prepare the benchmark column
    benchmark_df.set_index('Date', inplace=True)
    benchmark_df = benchmark_df.sort_index()[['Close']].rename(columns={'Close': 'Benchmark'})
    
    # Align dates
    start_date = max(funds_nav_df.index.min(), benchmark_df.index.min())
    end_date = min(funds_nav_df.index.max(), benchmark_df.index.max())
    
    funds_nav_df = funds_nav_df.loc[start_date:end_date]
    benchmark_df = benchmark_df.loc[start_date:end_date]
    
    combined_df = funds_nav_df.copy()
    combined_df['Benchmark'] = benchmark_df['Benchmark']
    combined_df.dropna(inplace=True)
    
    return combined_df

def calculate_periodic_cagr(funds_cumret):
    """Calculate available periodic CAGR values with robust date handling"""
    if len(funds_cumret) < 2:
        return pd.DataFrame()
    
    end_date = funds_cumret.index[-1]
    periods = {
        '1M': 30,
        '3M': 90,
        '6M': 180,
        '1Y': 365,
        '2Y': 365*2,
        '3Y': 365*3,
        '5Y': 365*5
    }
    
    cagr_results = pd.DataFrame()
    
    for period_name, days in periods.items():
        if len(funds_cumret) < days:
            continue
            
        start_date = end_date - timedelta(days=days)
        mask = (funds_cumret.index >= start_date) & (funds_cumret.index <= end_date)
        period_data = funds_cumret.loc[mask]
        
        if len(period_data) < 2:
            continue
            
        years = days/365.25
        final_values = period_data.iloc[-1]
        initial_values = period_data.iloc[0]
        period_cagr = (final_values / initial_values) ** (1 / years) - 1
        cagr_results[period_name] = period_cagr
        
    return cagr_results

def calculate_composite_score(returns_df, cumret_df, drawdowns, risk_free_rate=0.0586):
    """Calculate composite score with fallback options"""
    periodic_cagr = calculate_periodic_cagr(cumret_df)
    
    if periodic_cagr.empty:
        return pd.DataFrame()
    
    # Use best available CAGR period
    for period in ['1Y', '6M', '3M', '1M']:
        if period in periodic_cagr:
            cagr_col = period
            cagr_values = periodic_cagr[period]
            break
    else:
        return pd.DataFrame()
    
    sharpe = ((returns_df.mean() - risk_free_rate/252) / returns_df.std()) * np.sqrt(252)
    max_dd = drawdowns.min()
    volatility = returns_df.std() * np.sqrt(252)
    
    # Normalize metrics (0-1 scale)
    def safe_normalize(series):
        if series.max() == series.min():
            return pd.Series(0.5, index=series.index)
        return (series - series.min()) / (series.max() - series.min())
    
    norm_cagr = safe_normalize(cagr_values)
    norm_sharpe = safe_normalize(sharpe)
    norm_dd = 1 - safe_normalize(max_dd)  # Invert drawdown
    norm_vol = 1 - safe_normalize(volatility)  # Invert volatility
    
    # Weighted composite score
    composite_score = (0.4 * norm_cagr + 0.3 * norm_sharpe + 0.2 * norm_dd + 0.1 * norm_vol) * 100
    
    return pd.DataFrame({
        f'{cagr_col} CAGR': cagr_values,
        'Sharpe Ratio': sharpe,
        'Max Drawdown': max_dd,
        'Annualized Volatility': volatility,
        'Composite Score': composite_score
    }).sort_values('Composite Score', ascending=False)

def rolling_capm(returns_df, window=756, risk_free_rate=0.0586):
    """Calculate rolling CAPM metrics"""
    benchmark = returns_df['Benchmark']
    daily_rf = (1 + risk_free_rate)**(1/252) - 1
    rolling_results = {}

    for fund in returns_df.columns:
        if fund == 'Benchmark':
            continue

        alphas, betas, treynors = [], [], []
        dates = []

        for i in range(window, len(returns_df)):
            y = returns_df[fund].iloc[i-window:i].values.reshape(-1, 1)
            x = benchmark.iloc[i-window:i].values.reshape(-1, 1)
            model = LinearRegression().fit(x, y)
            alpha = model.intercept_[0]
            beta = model.coef_[0][0]
            treynor = (returns_df[fund].iloc[i-window:i].mean() - daily_rf) / beta if beta != 0 else np.nan
            alphas.append(alpha)
            betas.append(beta)
            treynors.append(treynor)
            dates.append(returns_df.index[i])

        df = pd.DataFrame({
            f'{fund}_Alpha': alphas,
            f'{fund}_Beta': betas,
            f'{fund}_Treynor': treynors
        }, index=dates)
        rolling_results[fund] = df

    return pd.concat(rolling_results.values(), axis=1)

def forecast_from_cumulative_navs(cumret_df, horizon_days=365):
    """Forecast NAV using Prophet"""
    df = cumret_df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a datetime index")

    plt.figure(figsize=(16, 9))
    forecast_final_values = {}

    for fund in df.columns:
        temp_df = df[[fund]].reset_index()
        temp_df.columns = ['ds', 'y']

        model = Prophet(daily_seasonality=True)
        model.fit(temp_df)

        future = model.make_future_dataframe(periods=horizon_days)
        forecast = model.predict(future)

        forecast_final_values[fund] = forecast['yhat'].iloc[-1]
        plt.plot(forecast['ds'], forecast['yhat'], label=fund)
        plt.text(forecast['ds'].iloc[-1], forecast['yhat'].iloc[-1], 
                f"{fund}: {forecast['yhat'].iloc[-1]:.2f}", fontsize=9)

    best_fund = max(forecast_final_values, key=forecast_final_values.get)
    ranked = sorted(forecast_final_values.items(), key=lambda x: x[1], reverse=True)
    
    st.subheader("📈 Final Forecasted NAVs")
    for rank, (fund, value) in enumerate(ranked, 1):
        highlight = " ⭐ BEST" if fund == best_fund else ""
        st.markdown(f"{rank}. **{fund}**: {value:.2f}{highlight}")

    plt.title("Forecasted NAV Comparison Across Funds")
    plt.xlabel("Date")
    plt.ylabel("Forecasted NAV")
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
    plt.grid(True)
    plt.tight_layout()
    st.pyplot(plt.gcf())

def funds_sharpe_ratio(funds_returns, rolling_window=756, annual_rf=0.05):
    """Calculate Sharpe ratios"""
    daily_rf = (1 + annual_rf)**(1/252) - 1
    annualized_sharpe = ((funds_returns.mean() - daily_rf)/funds_returns.std()) * np.sqrt(252)

    st.subheader("📌 Annualized Sharpe Ratios")
    st.dataframe(annualized_sharpe.rename("Sharpe Ratio"))

    rolling_sharpe = (funds_returns.rolling(rolling_window).mean() - daily_rf) / funds_returns.rolling(rolling_window).std() * np.sqrt(252)

    plt.figure(figsize=(14, 6))
    for col in rolling_sharpe.columns:
        plt.plot(rolling_sharpe.index, rolling_sharpe[col], label=col)

    plt.axhline(1, color='gray', linestyle='--', linewidth=1, label='Sharpe = 1')
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8, label='Sharpe = 0')
    plt.title(f"Rolling {int(rolling_window/252)}-Year Annualized Sharpe Ratios")
    plt.xlabel("Date")
    plt.ylabel("Sharpe Ratio")
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
    plt.grid(True)
    plt.tight_layout()
    st.pyplot(plt.gcf())

def funds_sortino_ratio(funds_returns, rolling_window=756, annual_rf=0.05):
    """Calculate Sortino ratios"""
    daily_rf = (1 + annual_rf)**(1/252) - 1
    downside_returns = funds_returns[funds_returns < daily_rf]
    annualized_sortino = ((funds_returns.mean() - daily_rf) / downside_returns.std()) * np.sqrt(252)

    st.subheader("📌 Annualized Sortino Ratios")
    st.dataframe(annualized_sortino.rename("Sortino Ratio"))

    def rolling_sortino_ratio(returns, window):
        def sortino(subset):
            downside = subset[subset < daily_rf]
            if downside.std() == 0 or len(downside) == 0:
                return np.nan
            return ((subset.mean() - daily_rf) / downside.std()) * np.sqrt(252)
        return returns.rolling(window=window).apply(sortino, raw=False)

    rolling_sortino = rolling_sortino_ratio(funds_returns, window=rolling_window)

    plt.figure(figsize=(14, 6))
    for col in rolling_sortino.columns:
        plt.plot(rolling_sortino.index, rolling_sortino[col], label=col)

    plt.axhline(1, color='gray', linestyle='--', linewidth=1, label='Sortino = 1')
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8, label='Sortino = 0')
    plt.title(f"Rolling {int(rolling_window/252)}-Year Annualized Sortino Ratios")
    plt.xlabel("Date")
    plt.ylabel("Sortino Ratio")
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
    plt.grid(True)
    plt.tight_layout()
    st.pyplot(plt.gcf())

def capm_metrics(returns_df, risk_free_rate=0.0586):
    """Calculate CAPM metrics"""
    benchmark_ret = returns_df['Benchmark'].values.reshape(-1, 1)
    st.subheader("📉 CAPM Metrics vs Benchmark")
    results = {}

    for col in returns_df.columns:
        if col != 'Benchmark':
            X = benchmark_ret
            y = returns_df[col].values.reshape(-1, 1)
            model = LinearRegression().fit(X, y)
            alpha = model.intercept_[0]
            beta = model.coef_[0][0]
            r_squared = model.score(X, y)
            treynor_ratio = (returns_df[col].mean() - risk_free_rate/252) / beta
            results[col] = [alpha * 252, beta, r_squared, treynor_ratio]

    capm_df = pd.DataFrame(results, index=['Alpha', 'Beta', 'R-squared', 'Treynor Ratio']).T
    st.dataframe(capm_df)

def plot_risk_matrix(score_df):
    """Visualize funds in risk-return space"""
    if 'Annualized Volatility' not in score_df.columns or score_df.shape[0] < 2:
        st.warning("Insufficient data for risk matrix")
        return
    
    plt.figure(figsize=(10, 6))
    risk_median = score_df['Annualized Volatility'].median()
    
    # Use first available CAGR column
    cagr_col = [col for col in score_df.columns if 'CAGR' in col][0]
    return_median = score_df[cagr_col].median()
    
    for fund in score_df.index:
        x = score_df.loc[fund, 'Annualized Volatility']
        y = score_df.loc[fund, cagr_col]
        color = 'green' if (x <= risk_median and y >= return_median) else \
                'orange' if (x > risk_median and y >= return_median) else \
                'red' if (x > risk_median and y < return_median) else \
                'blue'
        
        plt.scatter(x, y, color=color, s=100)
        plt.text(x, y, fund, fontsize=8, ha='right' if x > risk_median else 'left')
    
    plt.axvline(risk_median, color='gray', linestyle='--', linewidth=1)
    plt.axhline(return_median, color='gray', linestyle='--', linewidth=1)
    
    plt.text(0.9 * plt.xlim()[0], 0.9 * plt.ylim()[1], 'High Return\nLow Risk', ha='left', va='top', 
             bbox=dict(facecolor='green', alpha=0.5))
    plt.text(0.9 * plt.xlim()[1], 0.9 * plt.ylim()[1], 'High Return\nHigh Risk', ha='right', va='top', 
             bbox=dict(facecolor='orange', alpha=0.5))
    plt.text(0.9 * plt.xlim()[1], 0.9 * plt.ylim()[0], 'Low Return\nHigh Risk', ha='right', va='bottom', 
             bbox=dict(facecolor='red', alpha=0.5))
    plt.text(0.9 * plt.xlim()[0], 0.9 * plt.ylim()[0], 'Low Return\nLow Risk', ha='left', va='bottom', 
             bbox=dict(facecolor='blue', alpha=0.5))
    
    plt.title(f"Fund Risk-Return Matrix ({cagr_col} vs Volatility)")
    plt.xlabel("Annualized Volatility (Risk)")
    plt.ylabel(f"{cagr_col} (Return)")
    plt.grid(True)
    st.pyplot(plt.gcf())

def cluster_funds(returns_df, drawdowns, n_clusters=3, features_list=['Mean Return', 'Volatility', 'Max Drawdown']):
    """Cluster funds based on characteristics"""
    n_samples = len(returns_df.columns)
    
    # Adjust cluster count if insufficient funds
    n_clusters = min(n_clusters, n_samples) if n_samples > 1 else 1
    
    if n_clusters < 1:
        return pd.DataFrame(), 0.0
    
    features = pd.DataFrame({
        'Mean Return': returns_df.mean(),
        'Volatility': returns_df.std(),
        'Skewness': returns_df.skew(),
        'Kurtosis': returns_df.kurtosis(),
        'Max Drawdown': drawdowns.min(),
        'Sharpe Ratio': (returns_df.mean() / returns_df.std()) * np.sqrt(252)
    })
    
    features = features[features_list]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(scaled_features)
    silhouette_avg = silhouette_score(scaled_features, clusters) if n_clusters > 1 else 0.0
    
    features['Cluster'] = [f'Group {c+1}' for c in clusters]
    return features.sort_values('Cluster'), silhouette_avg

def plot_rolling_cagr(funds_rolling_1y, funds_rolling_3y):
    """Plot rolling CAGR graphs"""
    st.subheader("1 Year Rolling CAGR")
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    funds_rolling_1y.plot(ax=ax1)
    ax1.set_title('1 Year Rolling CAGR')
    ax1.set_ylabel('Annualized Return')
    ax1.set_xlabel('Date')
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, prop={'size': 8}, frameon=False)
    ax1.grid(True)
    st.pyplot(fig1)

    st.subheader("3 Year Rolling CAGR")
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    funds_rolling_3y.plot(ax=ax3)
    ax3.set_title('3 Year Rolling CAGR')
    ax3.set_ylabel('Annualized Return')
    ax3.set_xlabel('Date')
    ax3.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, prop={'size': 8}, frameon=False)
    ax3.grid(True)
    st.pyplot(fig3)

# --- Main Execution ---
if selected_scheme_names and benchmark_file:
    selected_scheme_codes = [scheme_name_to_code[name] for name in selected_scheme_names]
    
    try:
        benchmark_df = pd.read_csv(benchmark_file, skiprows=1)
        with st.spinner("Fetching and processing data..."):
            combined_data = get_data(selected_scheme_codes, benchmark_df)
            
            if combined_data.empty:
                st.error("No valid data available after alignment with benchmark")
            else:
                # Calculate all metrics
                returns_df = combined_data.pct_change().dropna()
                cumret_df = (1 + returns_df).cumprod()
                drawdowns = cumret_df / cumret_df.cummax() - 1
                periodic_cagr = calculate_periodic_cagr(cumret_df)
                score_df = calculate_composite_score(returns_df, cumret_df, drawdowns)
                rolling_capm_df = rolling_capm(returns_df, window=capm_window)
                
                # Calculate rolling CAGRs
                def rolling_cagr(series, window_days):
                    return (series / series.shift(window_days)) ** (365.25 / window_days) - 1
                
                funds_rolling_1y = cumret_df.apply(lambda x: rolling_cagr(x, 365), axis=0)
                funds_rolling_3y = cumret_df.apply(lambda x: rolling_cagr(x, 365*3), axis=0)
                
                # Clustering
                if len(selected_scheme_names) >= 2:
                    cluster_results, silhouette_avg = cluster_funds(
                        returns_df, drawdowns, n_clusters, cluster_features)
                else:
                    cluster_results, silhouette_avg = pd.DataFrame(), 0.0
                
                # Set up tabs
                tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
                    "📊 NAV & Returns", "📉 Risk Metrics", "🔮 Forecast", 
                    "🖐 Risk-Adjusted", "📉 Rolling CAPM", "🏆 Scoring", "🔍 Clustering"
                ])
                
                with tab1:
                    st.subheader("Combined NAV Data")
                    st.dataframe(combined_data.tail())
                    
                    st.subheader("Daily Returns")
                    st.dataframe(returns_df.tail())
                    
                    st.subheader("Cumulative Returns Plot")
                    plt.figure(figsize=(12, 6))
                    for col in cumret_df:
                        plt.plot(cumret_df.index, cumret_df[col], label=col)
                    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
                    plt.title("NAV Growth Comparison")
                    plt.xlabel("Date")
                    plt.ylabel("Cumulative NAV")
                    plt.grid(True)
                    st.pyplot(plt.gcf())
                    
                    if not periodic_cagr.empty:
                        st.subheader("Periodic CAGR Performance")
                        st.dataframe(periodic_cagr.style.format("{:.2%}"))
                    
                    st.subheader("Rolling CAGR Analysis")
                    plot_rolling_cagr(funds_rolling_1y, funds_rolling_3y)
                
                with tab2:
                    st.subheader("Standard Deviation")
                    st.dataframe(returns_df.std().rename("Standard Deviation"))
                    
                    st.subheader(f"Rolling Volatility (Window = {rolling_window} days)")
                    st.line_chart(returns_df.rolling(rolling_window).std())
                    
                    st.subheader("Drawdown Plot")
                    plt.figure(figsize=(12, 6))
                    for col in drawdowns:
                        plt.plot(drawdowns.index, drawdowns[col], label=col)
                    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
                    plt.title("Drawdown Plot")
                    plt.xlabel("Date")
                    plt.ylabel("Drawdown")
                    plt.grid(True)
                    st.pyplot(plt.gcf())
                    
                    st.subheader("Maximum Drawdown")
                    st.dataframe(drawdowns.min().rename("Max Drawdown"))
                
                with tab3:
                    forecast_from_cumulative_navs(cumret_df, horizon_days=forecast_horizon)
                
                with tab4:
                    funds_sharpe_ratio(returns_df, rolling_window=sharpe_window)
                    funds_sortino_ratio(returns_df, rolling_window=sortino_window)
                
                with tab5:
                    capm_metrics(returns_df)
                    
                    st.subheader("📉 Rolling CAPM Metrics")
                    st.write(f"Window size: {capm_window} days")
                    st.dataframe(rolling_capm_df.tail())
                    
                    st.subheader("Rolling Alpha")
                    plt.figure(figsize=(14, 6))
                    for col in rolling_capm_df.columns:
                        if 'Alpha' in col:
                            plt.plot(rolling_capm_df.index, rolling_capm_df[col], label=col)
                    plt.title(f"Rolling {int(capm_window/252)}-Year Alpha")
                    plt.xlabel("Date")
                    plt.ylabel("Rolling Alpha")
                    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
                    plt.grid(True)
                    st.pyplot(plt.gcf())
                    
                    st.subheader("Rolling Beta")
                    plt.figure(figsize=(14, 6))
                    for col in rolling_capm_df.columns:
                        if 'Beta' in col:
                            plt.plot(rolling_capm_df.index, rolling_capm_df[col], label=col)
                    plt.title(f"Rolling {int(capm_window/252)}-Year Beta")
                    plt.xlabel("Date")
                    plt.ylabel("Rolling Beta")
                    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
                    plt.grid(True)
                    st.pyplot(plt.gcf())
                    
                    st.subheader("Rolling Treynor Ratio")
                    plt.figure(figsize=(14, 6))
                    for col in rolling_capm_df.columns:
                        if 'Treynor' in col:
                            plt.plot(rolling_capm_df.index, rolling_capm_df[col], label=col)
                    plt.title(f"Rolling {int(capm_window/252)}-Year Treynor Ratio")
                    plt.xlabel("Date")
                    plt.ylabel("Treynor Ratio")
                    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
                    plt.grid(True)
                    st.pyplot(plt.gcf())
                
                with tab6:
                    if score_df.empty:
                        st.warning("Insufficient data for scoring (need at least 1 month of history)")
                    else:
                        st.subheader("🏆 Composite Fund Scoring")
                        st.dataframe(score_df.style.background_gradient(cmap='RdYlGn', subset=['Composite Score']))
                        
                        st.subheader("📊 Risk-Return Matrix")
                        plot_risk_matrix(score_df)
                        
                        st.markdown("""
                        ### 🔍 How to Interpret These Results
                        **1. Composite Score** ranks funds holistically (0-100)  
                        **2. Risk Matrix** shows trade-offs between return and volatility  
                        **3. Recommended Use**:  
                        - Aggressive investors: High Composite Scores  
                        - Conservative investors: Green quadrant (High Return/Low Risk)  
                        """)
                
                with tab7:
                    st.subheader("🔍 Fund Clustering Analysis")
                    
                    if len(selected_scheme_names) < 2:
                        st.warning("⚠️ Clustering requires at least 2 funds")
                    elif cluster_results.empty:
                        st.warning("⚠️ Insufficient data for clustering")
                    else:
                        st.write(f"Silhouette Score: {silhouette_avg:.2f} (Closer to 1 indicates better separation)")
                        
                        st.subheader("Cluster Assignments")
                        st.dataframe(cluster_results)
                        
                        if len(cluster_features) >= 2:
                            st.subheader("Cluster Visualization")
                            fig, ax = plt.subplots(figsize=(10, 6))
                            sns.scatterplot(
                                data=cluster_results,
                                x=cluster_features[0],
                                y=cluster_features[1],
                                hue='Cluster',
                                palette='viridis',
                                s=100,
                                ax=ax
                            )
                            
                            for i, row in cluster_results.iterrows():
                                ax.text(
                                    row[cluster_features[0]],
                                    row[cluster_features[1]],
                                    i,
                                    fontsize=8,
                                    ha='center',
                                    va='center'
                                )
                            
                            plt.title(f"Fund Clusters by {cluster_features[0]} vs {cluster_features[1]}")
                            plt.grid(True)
                            st.pyplot(fig)
                            
                            if len(cluster_features) >= 3:
                                st.subheader("3D Cluster Visualization")
                                fig = plt.figure(figsize=(10, 8))
                                ax = fig.add_subplot(111, projection='3d')
                                
                                colors = cm.viridis(np.linspace(0, 1, len(cluster_results['Cluster'].unique())))
                                color_map = dict(zip(cluster_results['Cluster'].unique(), colors))
                                
                                for cluster in cluster_results['Cluster'].unique():
                                    cluster_data = cluster_results[cluster_results['Cluster'] == cluster]
                                    ax.scatter(
                                        cluster_data[cluster_features[0]],
                                        cluster_data[cluster_features[1]],
                                        cluster_data[cluster_features[2]],
                                        color=color_map[cluster],
                                        label=cluster,
                                        s=100
                                    )
                                
                                ax.set_xlabel(cluster_features[0])
                                ax.set_ylabel(cluster_features[1])
                                ax.set_zlabel(cluster_features[2])
                                ax.set_title("3D Cluster Visualization")
                                ax.legend()
                                st.pyplot(fig)
                        
                        st.markdown("""
                        ### 📌 How to Use Clusters
                        1. **Diversification**: Select funds from different clusters  
                        2. **Style Analysis**: Understand common characteristics  
                        3. **Peer Comparison**: Compare funds within same cluster  
                        """)
                
                st.success("✅ Analysis completed successfully!")
    
    except Exception as e:
        st.error(f"An error occurred during processing: {str(e)}")
        st.error("Please check your inputs and try again")
else:
    st.info("👆 Please select at least one fund and upload a benchmark CSV to continue.")