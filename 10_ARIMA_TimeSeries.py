# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns
# from scipy import stats
# import os
# from statsmodels.tsa.arima.model import ARIMA
# from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# def parse_mixed_excel_date(val):
#     val_str = str(val).strip()
#     if val_str.isdigit():
#         return pd.to_datetime(int(val_str), unit="D", origin="1899-12-30")
#     return pd.to_datetime(val_str, format="mixed", dayfirst=True, errors="coerce")

# # Ensure output directory exists
# os.makedirs("./outputs", exist_ok=True)

# ### ==========================================
# ### 1. LOAD & MERGE DATASETS
# ### ==========================================
# aqi_df = pd.read_csv("./archive/Delhi_AQIBulletins.csv")
# weather_df = pd.read_csv("./archive/DelhiDailyTemperatureData_1951To2024.csv")

# # Clean AQI data: standardize headers and isolate Delhi
# aqi_df.columns = aqi_df.columns.str.strip().str.lower()
# if "city" in aqi_df.columns:
#     aqi_df = aqi_df[aqi_df["city"].str.strip().str.lower() == "delhi"].copy()

# aqi_df["Date"] = pd.to_datetime(aqi_df["date"], format="mixed", errors="coerce")

# # Automatically pick the numeric AQI column ("index value" in Delhi_AQIBulletins.csv)
# aqi_col = next((c for c in ["index value", "indexvalue", "aqi"] if c in aqi_df.columns), None)
# if aqi_col is None:
#     raise KeyError(f"Could not find numeric AQI column. Available columns: {aqi_df.columns.tolist()}")

# aqi_df["AQI"] = pd.to_numeric(aqi_df[aqi_col], errors="coerce")

# # Clean Weather data: fix Excel serial dates & coerce numeric columns
# weather_df["Date"] = weather_df["Date"].apply(parse_mixed_excel_date)
# for col in ["Temp Max", "Temp Min", "Rain"]:
#     weather_df[col] = pd.to_numeric(weather_df[col], errors="coerce")

# weather_df["MeanTemp"] = (weather_df["Temp Max"] + weather_df["Temp Min"]) / 2.0

# # Merge on Date and drop invalid rows
# df = pd.merge(
#     aqi_df[["Date", "AQI"]],
#     weather_df[["Date", "MeanTemp", "Rain"]],
#     on="Date",
#     how="inner"
# )
# df = df.sort_values("Date").dropna(subset=["Date", "AQI", "MeanTemp", "Rain"]).reset_index(drop=True)

# # Feature engineering: daily temperature change & rainfall categories
# df["Temp_Change"] = df["MeanTemp"].diff()
# df["Rain_Category"] = pd.cut(
#     df["Rain"],
#     bins=[-0.1, 0.0, 5.0, 20.0, np.inf],
#     labels=["Dry (0 mm)", "Light (0.1–5 mm)", "Moderate (5–20 mm)", "Heavy (>20 mm)"]
# )

# print(f"Successfully merged {len(df)} valid daily records.")

# ### ==========================================
# ### 2. STATISTICAL CORRELATION SUMMARY
# ### ==========================================
# def report_correlation(x, y, label):
#     valid = pd.DataFrame({
#         "x": pd.to_numeric(x, errors="coerce"),
#         "y": pd.to_numeric(y, errors="coerce")
#     }).dropna()
#     r_p, p_p = stats.pearsonr(valid["x"], valid["y"])
#     r_s, p_s = stats.spearmanr(valid["x"], valid["y"])
#     print(f"\n--- {label} (n = {len(valid)}) ---")
#     print(f"Pearson r  = {r_p:.4f} (p = {p_p:.4e})")
#     print(f"Spearman ρ = {r_s:.4f} (p = {p_s:.4e})")
#     return r_p, p_p, r_s, p_s

# r_temp, p_temp, rs_temp, _ = report_correlation(df["MeanTemp"], df["AQI"], "Mean Temperature vs. AQI")
# r_dtemp, p_dtemp, rs_dtemp, _ = report_correlation(df["Temp_Change"], df["AQI"], "Daily Temp Change (ΔT) vs. AQI")
# r_rain, p_rain, rs_rain, _ = report_correlation(df["Rain"], df["AQI"], "Daily Rainfall vs. AQI")

# # Mann-Whitney U test: Dry Days (Rain == 0) vs. Rainy Days (Rain > 0)
# dry_aqi = df.loc[df["Rain"] == 0, "AQI"]
# rainy_aqi = df.loc[df["Rain"] > 0, "AQI"]
# u_stat, p_mw = stats.mannwhitneyu(dry_aqi, rainy_aqi, alternative="greater")
# print(f"\n--- Dry vs. Rainy Days AQI Comparison ---")
# print(f"Dry Days   (n={len(dry_aqi)}): Mean AQI = {dry_aqi.mean():.2f}, Median = {dry_aqi.median():.2f}")
# print(f"Rainy Days (n={len(rainy_aqi)}): Mean AQI = {rainy_aqi.mean():.2f}, Median = {rainy_aqi.median():.2f}")
# print(f"Mann-Whitney U test (Dry > Rainy): p = {p_mw:.4e}")

# ### ==========================================
# ### 3. GENERATE 4 SEPARATE STANDALONE GRAPHS
# ### ==========================================
# sns.set_theme(style="whitegrid", context="notebook")

# # Graph 1: Mean Temperature vs. AQI
# plt.figure(figsize=(8, 6))
# sns.regplot(
#     data=df, x="MeanTemp", y="AQI",
#     scatter_kws={"alpha": 0.35, "s": 25, "color": "#2b5c8f"},
#     line_kws={"color": "#d62728", "linewidth": 2}
# )
# plt.title(f"Mean Temperature vs. AQI\n(Pearson r = {r_temp:.3f}, Spearman ρ = {rs_temp:.3f})", fontweight="bold")
# plt.xlabel("Daily Mean Temperature (°C)")
# plt.ylabel("AQI")
# plt.tight_layout()
# plt.savefig("./outputs/Graph_1_MeanTemp_vs_AQI.png", dpi=300)
# plt.close()

# # Graph 2: Daily Temperature Change (ΔT) vs. AQI
# plt.figure(figsize=(8, 6))
# sns.regplot(
#     data=df, x="Temp_Change", y="AQI",
#     scatter_kws={"alpha": 0.35, "s": 25, "color": "#2ca02c"},
#     line_kws={"color": "#d62728", "linewidth": 2}
# )
# plt.title(f"Daily Temperature Change (ΔT) vs. AQI\n(Pearson r = {r_dtemp:.3f}, Spearman ρ = {rs_dtemp:.3f})", fontweight="bold")
# plt.xlabel("Daily Temperature Change (°C)")
# plt.ylabel("AQI")
# plt.tight_layout()
# plt.savefig("./outputs/Graph_2_TempChange_vs_AQI.png", dpi=300)
# plt.close()

# # Graph 3: Daily Rainfall vs. AQI
# plt.figure(figsize=(8, 6))
# sns.regplot(
#     data=df, x="Rain", y="AQI",
#     scatter_kws={"alpha": 0.35, "s": 25, "color": "#17becf"},
#     line_kws={"color": "#d62728", "linewidth": 2}
# )
# plt.title(f"Daily Rainfall vs. AQI\n(Pearson r = {r_rain:.3f}, Spearman ρ = {rs_rain:.3f})", fontweight="bold")
# plt.xlabel("Daily Rainfall (mm)")
# plt.ylabel("AQI")
# plt.tight_layout()
# plt.savefig("./outputs/Graph_3_Rainfall_vs_AQI.png", dpi=300)
# plt.close()

# # Graph 4: Dry Days vs. Rainy Days AQI Distribution (Boxplot + Stripplot)
# plt.figure(figsize=(8, 6))
# df["Rain_Status"] = np.where(df["Rain"] == 0, "Dry Days (Rain = 0mm)", "Rainy Days (Rain > 0mm)")
# sns.boxplot(data=df, x="Rain_Status", y="AQI", palette="Set2", boxprops=dict(alpha=0.8))
# sns.stripplot(data=df, x="Rain_Status", y="AQI", color="black", alpha=0.3, jitter=0.2, size=4)
# plt.title(f"Dry vs. Rainy Days AQI Distribution\n(Mann-Whitney U p = {p_mw:.3e})", fontweight="bold")
# plt.xlabel("Meteorological Condition")
# plt.ylabel("AQI")
# plt.tight_layout()
# plt.savefig("./outputs/Graph_4_Dry_vs_Rainy_AQI.png", dpi=300)
# plt.close()

# print("\nAll 4 standalone graphs successfully generated and saved to './outputs/' directory.")

# def run_peak_winter_collapsed_arima():
#     os.makedirs("./outputs", exist_ok=True)
#     file_path = "./archive/india_city_aqi_2015_2023.csv"
    
#     if not os.path.exists(file_path):
#         print(f"[Error] Dataset file not found at: {file_path}")
#         return

#     # 1. Load and parse dataset
#     print(f"[ETL] Loading dataset from {file_path}...")
#     df = pd.read_csv(file_path)
#     df.columns = df.columns.str.lower()
#     df['date'] = pd.to_datetime(df['date'])
    
#     # Isolate Delhi metropolitan corridor
#     df_delhi = df[df['city'].str.lower() == 'delhi'].copy()
#     df_delhi = df_delhi.sort_values('date').set_index('date')
    
#     # Resample to continuous daily frequency
#     df_daily = df_delhi[['pm25']].resample('D').mean()
#     df_daily['pm25'] = df_daily['pm25'].ffill().bfill()
#     df_daily.index = pd.to_datetime(df_daily.index)
    
#     # 2. Filter strictly for Peak Winter months (Oct, Nov, Dec) from 2015 onwards
#     df_winter = df_daily[
#         (df_daily.index.year >= 2015) & 
#         (df_daily.index.month.isin([10, 11, 12]))
#     ].copy()
    
#     # Sort chronologically and reset index to create a clean sequential block
#     df_winter = df_winter.sort_values('date').reset_index()
#     print(f"[ETL] Filtered to {len(df_winter)} peak winter daily records (Oct–Dec, 2015+).")
    
#     # 3. Train-Test Split (Hold out the last 30 days of the latest winter for validation)
#     test_days = 30
#     train_data = df_winter['pm25'][:-test_days]
#     test_data = df_winter['pm25'][-test_days:]
    
#     # Create integer plotting indices matching the train/test split
#     train_idx = np.arange(len(train_data))
#     test_idx = np.arange(len(train_data), len(df_winter))
    
#     print(f"Training winter samples: {len(train_data)} | Testing holdout samples: {len(test_data)}")
    
#     # 4. Configure and Fit ARIMA Model
#     print("[Modeling] Fitting ARIMA(2,1,2) on peak winter PM2.5 series...")
#     model = ARIMA(train_data, order=(2, 1, 2))
#     fitted_model = model.fit()
    
#     # 5. Out-of-Sample Forecasting
#     forecast_result = fitted_model.get_forecast(steps=test_days)
#     forecast_mean = forecast_result.predicted_mean
#     conf_int = forecast_result.conf_int()
    
#     # Performance Metrics
#     mae = mean_absolute_error(test_data, forecast_mean)
#     rmse = root_mean_squared_error(test_data, forecast_mean)
    
#     print("\n" + "="*45)
#     print("  PEAK WINTER ARIMA FORECAST PERFORMANCE  ")
#     print("="*45)
#     print(f"Mean Absolute Error (MAE)     : {mae:.2f} µg/m³")
#     print(f"Root Mean Squared Error (RMSE): {rmse:.2f} µg/m³")
#     print("="*45 + "\n")
    
#     # 6. Visualization with Collapsed Off-Season Gaps
#     plt.figure(figsize=(14, 6))
    
#     # Plot training history against integer indices
#     plt.plot(train_idx, train_data, label='Historical Peak Winters (Oct–Dec)', color='royalblue', linewidth=1.5)
#     # Plot test ground truth
#     plt.plot(test_idx, test_data, label='Actual Winter Test Values', color='black', marker='o', markersize=4)
#     # Plot ARIMA forecast over the test window indices
#     plt.plot(test_idx, forecast_mean, label='ARIMA Winter Forecast', color='crimson', linestyle='--', linewidth=2)
    
#     plt.fill_between(test_idx, 
#                      conf_int.iloc[:, 0], 
#                      conf_int.iloc[:, 1], 
#                      color='crimson', alpha=0.15, label='95% Confidence Interval')
    
#     # Format X-Axis to show the start of each winter season (November)
#     df_winter['year'] = df_winter['date'].dt.year
#     # Find indices where a new winter season begins (November)
#     year_starts = df_winter[(df_winter['date'].dt.month == 11)].drop_duplicates(subset=['year'], keep='first')
    
#     plt.xticks(year_starts.index, year_starts['year'], fontweight='bold')
    
#     # Draw vertical dashed markers between winter blocks for clarity
#     for idx in year_starts.index[1:]:
#         plt.axvline(x=idx, color='#7f8c8d', linestyle='--', alpha=0.5, zorder=0)

#     plt.title("ARIMA Focused Forecasting: Stitched Peak Winters (Oct–Dec) in Delhi", fontsize=12, fontweight='bold', pad=15)
#     plt.xlabel("Concentrated Post-Monsoon / Winter Windows (Off-Season Months Omitted)")
#     plt.ylabel("PM2.5 Concentration ($\mu g/m^3$)")
#     plt.legend(loc='upper left')
#     plt.grid(True, axis='y', alpha=0.3)
#     plt.tight_layout()
    
#     plt.savefig('./outputs/ARIMA_Peak_Winter_Collapsed_Forecast.png', dpi=300)
#     plt.close()
#     print("[Success] Collapsed peak winter ARIMA plot saved to './outputs/ARIMA_Peak_Winter_Collapsed_Forecast.png'.")

# run_peak_winter_collapsed_arima()

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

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
    print(f"Mean Absolute Error (MAE)     : {mae:.2f} µg/m³")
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

    output_path = './outputs/ARIMA_Peak_Pollution_Weekly_Forecast_Clean.png'
    plt.savefig(output_path, dpi=300)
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
    print(f"Mean Absolute Error (MAE)     : {mae:.2f} µg/m³")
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

    output_path = './outputs/ARIMA_Peak_Pollution_Monthly_OctJan_Forecast.png'
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[Success] Clean peak pollution monthly ARIMA plot saved to '{output_path}'.")


if __name__ == "__main__":
    run_peak_pollution_weekly_arima()
    run_peak_pollution_monthly_arima()