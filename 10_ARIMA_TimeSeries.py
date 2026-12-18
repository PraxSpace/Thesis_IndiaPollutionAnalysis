import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
plt.rcParams['svg.fonttype'] = 'none'

def run_peak_pollution_weekly_arima():
    os.makedirs("./outputs", exist_ok=True)
    file_path = "./archive/india_city_aqi_2015_2023.csv"
    if not os.path.exists(file_path):
        print(f"[Error] Dataset file not found at: {file_path}")
        return
    # 1. Load and parse CPCB AQI dataset
    print(f"[ETL] Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip().str.lower()
    df['date'] = pd.to_datetime(df['date'])
    # Isolate Delhi and set chronological DatetimeIndex
    df_delhi = df[df['city'].str.strip().str.lower() == 'delhi'].copy()
    df_delhi = df_delhi.sort_values('date').set_index('date')
    # 2. Resample to Weekly Frequency FIRST (prevents generating empty off-season rows)
    df_weekly = df_delhi[['pm25']].resample('W').mean()
    df_weekly['pm25'] = df_weekly['pm25'].ffill().bfill()
    df_weekly.index = pd.to_datetime(df_weekly.index)
    # 3. Filter strictly for Peak Pollution Months (Oct, Nov, Dec) from 2015 onwards
    df_peak = df_weekly[
        (df_weekly.index.year >= 2015) &
        (df_weekly.index.month.isin([10, 11, 12]))
    ].copy()
    # Reset index to collapse off-season gaps completely (Dec 2015 -> Oct 2016)
    df_peak = df_peak.reset_index()
    df_peak['year'] = df_peak['date'].dt.year
    print(f"[ETL] Filtered to {len(df_peak)} peak pollution weekly records (Oct–Dec, 2015+).")
    # 4. Stationarity Check (ADF Test)
    adf_result = adfuller(df_peak['pm25'])
    print(f"\n[Diagnostics] ADF Statistic: {adf_result[0]:.4f} | p-value: {adf_result[1]:.4e}")
    # 5. Train-Test Split (Hold out the last 8 weeks of the latest peak season)
    test_weeks = 8
    train_data = df_peak['pm25'].iloc[:-test_weeks].reset_index(drop=True)
    test_data = df_peak['pm25'].iloc[-test_weeks:].reset_index(drop=True)
    train_idx = np.arange(len(train_data))
    test_idx = np.arange(len(train_data), len(df_peak))
    print(f"Training weekly samples: {len(train_data)} | Testing holdout samples: {len(test_data)}")
    # 6. Fit ARIMA Model
    print("[Modeling] Fitting ARIMA(1,1,1) on peak pollution weekly series...")
    model = ARIMA(train_data, order=(1, 1, 1))
    fitted_model = model.fit()
    print(fitted_model.summary())
    # 7. Out-of-Sample Forecast & Confidence Intervals
    forecast_result = fitted_model.get_forecast(steps=test_weeks)
    forecast_mean = forecast_result.predicted_mean.values
    conf_int = forecast_result.conf_int().values
    # Performance Metrics
    mae = mean_absolute_error(test_data, forecast_mean)
    rmse = np.sqrt(mean_squared_error(test_data, forecast_mean))
    print("\n" + "=" * 50)
    print(" PEAK POLLUTION (OCT–DEC) WEEKLY ARIMA PERFORMANCE ")
    print("=" * 50)
    print(f"Mean Absolute Error (MAE) : {mae:.2f} µg/m³")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} µg/m³")
    print("=" * 50 + "\n")
    # 8. Visualization (No horizontal lines, clean breaks between years)
    plt.figure(figsize=(14, 6))
    train_plot_df = pd.DataFrame({
        'pm25': train_data.values,
        'x_idx': train_idx,
        'year': df_peak['year'].iloc[:len(train_data)].values
    })
    # Plot each historical peak season as a separate segment
    first_legend = True
    for yr, group in train_plot_df.groupby('year'):
        label = 'Historical Peak Seasons (Oct–Dec Weekly)' if first_legend else None
        plt.plot(group['x_idx'], group['pm25'], color='royalblue', linewidth=1.8, label=label)
        first_legend = False
    # Plot Actual Test Values and ARIMA Forecast
    plt.plot(test_idx, test_data.values, label='Actual Test Values (Ground Truth)', color='black', marker='o', markersize=5)
    plt.plot(test_idx, forecast_mean, label='ARIMA Weekly Forecast', color='crimson', linestyle='--', linewidth=2.5)
    plt.fill_between(
        test_idx,
        conf_int[:, 0],
        conf_int[:, 1],
        color='crimson',
        alpha=0.15,
        label='95% Confidence Interval'
    )
    # Mark the start of each year's Oct–Dec block on the X-axis
    year_starts = df_peak.drop_duplicates(subset=['year'], keep='first')
    plt.xticks(year_starts.index, year_starts['year'], fontweight='bold')
    for idx in year_starts.index[1:]:
        plt.axvline(x=idx, color='#7f8c8d', linestyle='--', alpha=0.5, zorder=0)
    plt.title("ARIMA Weekly Forecasting: Peak Pollution Months (Oct–Dec) in Delhi", fontsize=12, fontweight='bold', pad=15)
    plt.xlabel("Concentrated Peak Windows (Jan–Sep Completely Omitted)")
    plt.ylabel(r"PM2.5 Concentration ($\mu g/m^3$)")
    plt.legend(loc='upper left')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    output_path = './outputs/ARIMA_Peak_Pollution_Weekly_Forecast_Clean.svg'
    plt.savefig(output_path, dpi=300, format='svg', bbox_inches='tight')
    plt.close()
    print(f"[Success] Clean peak pollution weekly ARIMA plot saved to '{output_path}'.")

def run_peak_pollution_monthly_arima():
    os.makedirs("./outputs", exist_ok=True)
    file_path = "./archive/india_city_aqi_2015_2023.csv"
    if not os.path.exists(file_path):
        print(f"[Error] Dataset file not found at: {file_path}")
        return
    # 1. Load and parse CPCB AQI dataset
    print(f"[ETL] Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip().str.lower()
    df['date'] = pd.to_datetime(df['date'])
    # Isolate Delhi and set chronological DatetimeIndex
    df_delhi = df[df['city'].str.strip().str.lower() == 'delhi'].copy()
    df_delhi = df_delhi.sort_values('date').set_index('date')
    # 2. Resample to Monthly Frequency FIRST (prevents generating empty off-season rows)
    df_monthly = df_delhi[['pm25']].resample('M').mean()
    df_monthly['pm25'] = df_monthly['pm25'].ffill().bfill()
    df_monthly.index = pd.to_datetime(df_monthly.index)
    # 3. Filter strictly for Peak Pollution Months (Oct, Nov, Dec, Jan) from 2015 onwards
    df_peak = df_monthly[
        (df_monthly.index.year >= 2015) &
        (df_monthly.index.month.isin([10, 11, 12, 1]))
    ].copy()
    # Reset index to collapse off-season gaps (Jan -> Oct)
    df_peak = df_peak.reset_index()
    # Assign a continuous season label (e.g., Oct-Dec 2015 + Jan 2016 -> "2015-16")
    season_start_year = np.where(
        df_peak['date'].dt.month == 1,
        df_peak['date'].dt.year - 1,
        df_peak['date'].dt.year
    )
    df_peak['season'] = [f"{y}-{str(y + 1)[-2:]}" for y in season_start_year]
    print(f"[ETL] Filtered to {len(df_peak)} peak pollution monthly records (Oct–Jan, 2015+).")
    # 4. Stationarity Check (ADF Test)
    adf_result = adfuller(df_peak['pm25'])
    print(f"\n[Diagnostics] ADF Statistic: {adf_result[0]:.4f} | p-value: {adf_result[1]:.4e}")
    # 5. Train-Test Split (Hold out the last 4 peak months for validation)
    test_months = 4
    train_data = df_peak['pm25'].iloc[:-test_months].reset_index(drop=True)
    test_data = df_peak['pm25'].iloc[-test_months:].reset_index(drop=True)
    train_idx = np.arange(len(train_data))
    test_idx = np.arange(len(train_data), len(df_peak))
    print(f"Training monthly samples: {len(train_data)} | Testing holdout samples: {len(test_data)}")
    # 6. Fit ARIMA Model
    print("[Modeling] Fitting ARIMA(1,1,1) on peak pollution monthly series...")
    model = ARIMA(train_data, order=(1, 1, 1))
    fitted_model = model.fit()
    print(fitted_model.summary())
    # 7. Out-of-Sample Forecast & Confidence Intervals
    forecast_result = fitted_model.get_forecast(steps=test_months)
    forecast_mean = forecast_result.predicted_mean.values
    conf_int = forecast_result.conf_int().values
    # Performance Metrics
    mae = mean_absolute_error(test_data, forecast_mean)
    rmse = np.sqrt(mean_squared_error(test_data, forecast_mean))
    print("\n" + "=" * 52)
    print(" PEAK POLLUTION (OCT–JAN) MONTHLY ARIMA PERFORMANCE ")
    print("=" * 52)
    print(f"Mean Absolute Error (MAE) : {mae:.2f} µg/m³")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} µg/m³")
    print("=" * 52 + "\n")
    # 8. Visualization (Clean season-by-season breaks, no bridging lines across Feb–Sep)
    plt.figure(figsize=(14, 6))
    train_plot_df = pd.DataFrame({
        'pm25': train_data.values,
        'x_idx': train_idx,
        'season': df_peak['season'].iloc[:len(train_data)].values
    })
    # Plot each historical Oct–Jan season as a separate segment
    first_legend = True
    for season, group in train_plot_df.groupby('season', sort=False):
        label = 'Historical Peak Seasons (Oct–Jan Monthly)' if first_legend else None
        plt.plot(
            group['x_idx'],
            group['pm25'],
            color='royalblue',
            linewidth=2,
            marker='o',
            markersize=4,
            label=label
        )
        first_legend = False
    # Plot Actual Test Values and ARIMA Forecast
    plt.plot(test_idx, test_data.values, label='Actual Test Values (Ground Truth)', color='black', marker='o', markersize=6)
    plt.plot(test_idx, forecast_mean, label='ARIMA Monthly Forecast', color='crimson', linestyle='--', linewidth=2.5)
    plt.fill_between(
        test_idx,
        conf_int[:, 0],
        conf_int[:, 1],
        color='crimson',
        alpha=0.15,
        label='95% Confidence Interval'
    )
    # Mark the start of each Oct–Jan season on the X-axis
    season_starts = df_peak.drop_duplicates(subset=['season'], keep='first')
    plt.xticks(season_starts.index, season_starts['season'], fontweight='bold')
    for idx in season_starts.index[1:]:
        plt.axvline(x=idx, color='#7f8c8d', linestyle='--', alpha=0.5, zorder=0)
    plt.title("ARIMA Monthly Forecasting: Peak Pollution Months (Oct–Jan) in Delhi", fontsize=12, fontweight='bold', pad=15)
    plt.xlabel("Concentrated Peak Seasons (Feb–Sep Completely Omitted)")
    plt.ylabel(r"PM2.5 Concentration ($\mu g/m^3$)")
    plt.legend(loc='upper left')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    output_path = './outputs/ARIMA_Peak_Pollution_Monthly_OctJan_Forecast.svg'
    plt.savefig(output_path, dpi=300, format='svg', bbox_inches='tight')
    plt.close()
    print(f"[Success] Clean peak pollution monthly ARIMA plot saved to '{output_path}'.")
    
if __name__ == "__main__":
    run_peak_pollution_weekly_arima()
    run_peak_pollution_monthly_arima()